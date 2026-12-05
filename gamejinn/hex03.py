"""RQ-20 exact Hex 13x13 distance kernel and tactical two-ply shortcut.

Build on Linux/WSL using c++ -O3. Native game rules, panel, openings and scoring
remain upstream. This module accelerates the heuristic, not the game engine.
"""
from __future__ import annotations
import ctypes
from pathlib import Path
import subprocess
import time

INF = 1_000_000
CELLS = 169
CPP = r"""
#include <cstdint>
#include <array>
#include <deque>
#include <algorithm>
constexpr int N=13, C=N*N, INF=1000000;
static const std::array<std::array<int,6>,C> nbr=[]{
  std::array<std::array<int,6>,C> a{};
  const int dr[6]={-1,-1,0,0,1,1}, dc[6]={0,1,-1,1,-1,0};
  for(int i=0;i<C;++i) for(int k=0;k<6;++k){
    int r=i/N+dr[k], c=i%N+dc[k];
    a[i][k]=(r>=0 && r<N && c>=0 && c<N)? r*N+c : -1;
  }
  return a;
}();
static int distance(const uint8_t* b,int color){
  std::array<int,C> d; d.fill(INF);
  std::deque<int> q;
  for(int i=0;i<N;++i){
    int u=color==1?i:i*N;
    if(b[u]!=0 && b[u]!=color) continue;
    d[u]=(b[u]==color?0:1);
    if(d[u]==0)q.push_front(u);else q.push_back(u);
  }
  while(!q.empty()){
    int u=q.front();q.pop_front();
    for(int v:nbr[u]){
      if(v<0 || (b[v]!=0 && b[v]!=color))continue;
      int w=b[v]==color?0:1, nd=d[u]+w;
      if(nd<d[v]){
        d[v]=nd;
        if(w==0)q.push_front(v);else q.push_back(v);
      }
    }
  }
  int best=INF;
  for(int i=0;i<N;++i)
    best=std::min(best,d[color==1?(N-1)*N+i:i*N+N-1]);
  return best;
}
extern "C" void hex_distances(const uint8_t* b,int count,int color,int32_t* out){
  for(int i=0;i<count;++i)out[i]=distance(b+i*C,color);
}
"""


def build_kernel(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    src, lib = directory/"hex_distance.cpp", directory/"hex_distance.so"
    src.write_text(CPP, encoding="utf-8")
    subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(src),
                    "-o", str(lib)], check=True)
    return lib


class CompiledDistance:
    def __init__(self, path):
        self.library = ctypes.CDLL(str(Path(path).resolve()))
        self.fn = self.library.hex_distances
        self.fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
                            ctypes.c_int, ctypes.POINTER(ctypes.c_int32)]
        self.fn.restype = None

    def distance_list(self, boards, colour):
        if colour not in (1, 2):
            raise ValueError("invalid colour")
        boards = [list(b) for b in boards]
        if any(len(b) != CELLS or any(x not in (0, 1, 2) for x in b) for b in boards):
            raise ValueError("invalid board")
        raw = (ctypes.c_uint8*(CELLS*len(boards)))(*(int(x) for b in boards for x in b))
        out = (ctypes.c_int32*len(boards))()
        self.fn(raw, len(boards), colour, out)
        return list(out)

    def distances(self, boards, colour):
        import numpy as np
        arr = np.asarray(boards)
        if colour not in (1, 2) or arr.ndim != 2 or arr.shape[1] != CELLS:
            raise ValueError("invalid colour or shape")
        if not np.all((arr == 0) | (arr == 1) | (arr == 2)):
            raise ValueError("invalid board")
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        out = np.empty(len(arr), dtype=np.int32)
        self.fn(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), len(arr), int(colour),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        return out


def reference_distance(board, colour):
    """Independent heap Dijkstra reference for CPU parity tests."""
    from heapq import heappop, heappush
    dist, q = [INF]*CELLS, []
    for i in range(13):
        u = i if colour == 1 else 13*i
        if board[u] in (0, colour):
            d = int(board[u] == 0)
            dist[u] = d
            heappush(q, (d, u))
    while q:
        du, u = heappop(q)
        if du != dist[u]:
            continue
        r, c = divmod(u, 13)
        if (colour == 1 and r == 12) or (colour == 2 and c == 12):
            return du
        for dr, dc in ((-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0)):
            rr, cc = r+dr, c+dc
            if not (0 <= rr < 13 and 0 <= cc < 13):
                continue
            v = 13*rr+cc
            if board[v] not in (0, colour):
                continue
            dv = du+int(board[v] == 0)
            if dv < dist[v]:
                dist[v] = dv
                heappush(q, (dv, v))
    return INF


def min_reply_distance(distance):
    """Exact best reply with at least one empty cell.

    Filling one empty cell can lower the weight of any path by at most one.
    For finite positive distance, a minimizing path contains an empty cell,
    and filling it attains the lower bound. Connected and cut-off cases keep
    their respective distances. No board legality assumptions beyond empties.
    """
    if distance == INF:
        return INF
    if not 0 <= distance <= CELLS:
        raise ValueError("invalid distance")
    return max(0, distance-1)


def tactical_policy(kernel, *, top_k=8):
    """Same heuristic formula and top-K selection as the inherited implementation."""
    import numpy as np
    from .hex_adapter import _CENTER_WEIGHT
    if top_k < 1:
        raise ValueError("top_k must be positive")
    def choose(board, colour, rng):
        empty = np.flatnonzero(board == 0)
        if not len(empty):
            raise ValueError("no legal move")
        after = np.repeat(board[None, :], len(empty), 0)
        after[np.arange(len(empty)), empty] = colour
        other = 3-colour
        own = kernel.distances(after, colour)
        if (own == 0).any():
            return int(empty[np.flatnonzero(own == 0)[0]])
        theirs = kernel.distances(after, other)
        bonus = np.zeros(CELLS)
        steps = [((-2,1),(-1,0),(-1,1)),((-1,2),(-1,1),(0,1)),
                 ((1,1),(0,1),(1,0)),((2,-1),(1,0),(1,-1)),
                 ((1,-2),(1,-1),(0,-1)),((-1,-1),(0,-1),(-1,0))]
        for i in np.flatnonzero(board == colour):
            r, c = divmod(int(i), 13)
            for end, a, b in steps:
                rr, cc = r+end[0], c+end[1]
                if 0 <= rr < 13 and 0 <= cc < 13:
                    t = 13*rr+cc
                    m1, m2 = 13*(r+a[0])+c+a[1], 13*(r+b[0])+c+b[1]
                    if board[t] == board[m1] == board[m2] == 0:
                        bonus[t] += 1
        base = 1.05*theirs-1.15*own+.35*bonus[empty]+.15*_CENTER_WEIGHT[empty]
        k = min(top_k, len(empty))
        idx = np.argpartition(base, -k)[-k:]
        best, val = int(empty[idx[0]]), -1e18
        for i in idx:
            if len(empty) == 1:
                v = float(base[i])
            else:
                d = min_reply_distance(int(theirs[i]))
                v = -1e9 if d == 0 else float(base[i])+.45*d
            if v > val:
                best, val = int(empty[i]), v
        return best
    return choose


def native_parity(repo_root, kernel, *, count=32, top_k=8):
    """Compare against the actual pinned upstream heuristic and old policy."""
    import numpy as np
    from .hex_adapter import _import_hex, make_hex_policy
    engine, heuristic = _import_hex(Path(repo_root))
    rng = np.random.default_rng(20261204)
    old = make_hex_policy("tactical_lookahead", engine, heuristic, {"top_k": top_k})
    new = tactical_policy(kernel, top_k=top_k)
    times = {"old": [], "new": []}
    checked = 0
    for i in range(count):
        game = engine.HexGames(1, device="cpu")
        for _ in range(2+i%60):
            if bool(game.done[0]):
                break
            moves = np.flatnonzero(game.board[0].numpy() == 0)
            game.step([int(rng.choice(moves))])
        if bool(game.done[0]):
            continue
        board = game.board[0].numpy().copy()
        color = int(game.to_play[0])
        empty = np.flatnonzero(board == 0)
        after = np.repeat(board[None,:], len(empty), 0)
        after[np.arange(len(empty)),empty] = color
        for c in (1,2):
            assert np.array_equal(kernel.distances(after,c), heuristic.distances(after,c))
        t=time.perf_counter_ns()
        a=old(board,color,rng)
        times["old"].append((time.perf_counter_ns()-t)/1e6)
        t=time.perf_counter_ns()
        b=new(board,color,rng)
        times["new"].append((time.perf_counter_ns()-t)/1e6)
        assert a == b, (i,a,b)
        checked += 1
    if not checked:
        raise AssertionError("no live positions")
    return {"positions": checked, "action_parity": True,
            "distance_parity": True, "move_ms": times,
            "new_p95_ms": float(np.percentile(times["new"],95)),
            "new_max_ms": max(times["new"])}


def native_panel(repo_root, kernel, *, top_k=8, openings_count=4, split="dev", seed_offset=1800):
    """Run fresh opening offsets in the unchanged native engine, with 10ms clock.

    Use a separate frozen, externally controlled evaluator for final confirmation.
    """
    if split != "dev":
        raise PermissionError("this runner is development only")
    from unittest.mock import patch
    from . import hex_adapter as adapter
    old_factory = adapter.make_hex_policy
    old_openings = adapter.sample_2ply_openings
    def factory(name, engine, heuristic, params=None):
        if name == "compiled_tactical":
            return tactical_policy(kernel, top_k=top_k)
        return old_factory(name, engine, heuristic, params)
    def openings(split, count, seed_offset_unused=0):
        if not 0 <= seed_offset < 5000 or count+seed_offset > 5000:
            raise ValueError("opening offset outside dev partition")
        return old_openings(split, count, seed_offset)
    with patch.object(adapter, "make_hex_policy", factory), patch.object(adapter, "sample_2ply_openings", openings):
        result = adapter.evaluate_hex_policy(Path(repo_root), "compiled_tactical", split=split,
                                             openings_count=openings_count,
                                             params={"top_k": top_k, "opening_offset": seed_offset},
                                             move_clock_s=.010)
    return result


if __name__ == "__main__":
    import argparse, json
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--build-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--top-k",type=int,default=8)
    p.add_argument("--panel",action="store_true")
    a=p.parse_args()
    revision=subprocess.check_output(["git","-C",str(a.upstream),"rev-parse","HEAD"],text=True).strip()
    if revision != "708509eb569a1c1f7dcbf2461801e8eee1fde1f1":
        raise RuntimeError("wrong pinned upstream revision")
    if subprocess.check_output(["git","-C",str(a.upstream),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise RuntimeError("upstream tracked files modified")
    k=CompiledDistance(build_kernel(a.build_dir))
    report={"native_parity":native_parity(a.upstream,k,top_k=a.top_k)}
    if a.panel:
        report["native_panel"]=native_panel(a.upstream,k,top_k=a.top_k)
    a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
