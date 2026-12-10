(() => {
'use strict';
const TILE = 32, COLS = 16, ROWS = 12, W = 512, H = 384;
const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');
ctx.imageSmoothingEnabled = false;
const dlgBox = document.getElementById('dialogue-box');
const dlgSpeaker = document.getElementById('dlg-speaker');
const dlgText = document.getElementById('dlg-text');

const st = document.createElement('style');
st.textContent = '.opt{display:block;width:100%;margin:6px 0;padding:6px 10px;background:#162d54;color:#f0d98c;border:1px solid #d4af37;border-radius:6px;cursor:pointer;font-family:inherit;font-size:.8rem;text-align:left}.opt:hover{background:#22559c;color:#fff}';
document.head.appendChild(st);

let world = null, sprites = null, encounters = null;
let currentRoom = null, roomState = null;
let player = { x: 0, y: 0, hp: 100, maxHp: 100, mp: 60, maxMp: 60, xp: 0, level: 1, dinars: 0, facing: { x: 0, y: 1 } };
let unlockedBlades = ['wind'];
let blade = 'wind';
const BLADES = ['wind', 'water', 'flame', 'resonance'];
const BLADE_COLOR = { wind: '#7fd4a8', water: '#4db8e8', flame: '#f08a3c', resonance: '#e8d44d' };
let secretsFound = new Set();
let flags = new Set();
let visited = new Set();
let trust = 0;
let keys = {};
let charging = false, chargeTime = 0;
let projectiles = [], particles = [], toasts = [];
let minimap = false;
let frame = 0, fps = 60, lastT = performance.now();
let audioCtx = null;
let dialogueOpen = false;

const COLORS = { K: '#1a120b', W: '#f5ebd6', T: '#2e8b8b', G: '#d4af37', S: '#e0b184' };
const HIJAZ = [293.66, 311.13, 369.99, 392.00, 440.00, 466.16, 523.25, 587.33];

function chime(freq, dur = 0.4, type = 'sine', vol = 0.12) {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.type = type; o.frequency.value = freq;
    g.gain.setValueAtTime(vol, audioCtx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + dur);
    o.connect(g); g.connect(audioCtx.destination);
    o.start(); o.stop(audioCtx.currentTime + dur);
  } catch (e) {}
}
function secretChime() { HIJAZ.slice(0, 5).forEach((f, i) => setTimeout(() => chime(f, 0.5, 'triangle', 0.12), i * 90)); }
function toast(msg) { toasts.push({ msg, life: 180 }); }

function loadRoom(id, tx, ty) {
  currentRoom = world.rooms.find(r => r.id === id);
  visited.add(id);
  roomState = {
    enemies: (currentRoom.enemies || []).map(e => ({ ...e, maxHp: e.hp, px: e.x * TILE + 16, py: e.y * TILE + 16, cool: 0 })),
    chests: (currentRoom.chests || []).map(c => ({ ...c, opened: false })),
    braziers: (currentRoom.braziers || []).map(b => ({ ...b, lit: false })),
    blocks: (currentRoom.blocks || []).map(b => ({ ...b })),
    npcs: (currentRoom.npcs || []).map(n => ({ ...n })),
    frozen: new Set(), shattered: new Set(), illusionShattered: new Set(),
    rosetteDone: false
  };
  player.x = tx * TILE + TILE / 2; player.y = ty * TILE + TILE / 2;
  projectiles = []; particles = [];
}

function tileAt(tx, ty) {
  if (tx < 0 || ty < 0 || tx >= COLS || ty >= ROWS) return '#';
  const ch = currentRoom.grid[ty][tx];
  if (ch === '~' && roomState.frozen.has(tx + ',' + ty)) return 'I';
  if (ch === 'C' && roomState.shattered.has(tx + ',' + ty)) return '.';
  if (ch === 'F' && roomState.illusionShattered.has(tx + ',' + ty)) return '.';
  return ch;
}
function blocked(tx, ty) {
  const t = tileAt(tx, ty);
  return t === '#' || t === 'C' || t === '~' || t === 'F' || t === 'B';
}
function collides(x, y, r) {
  for (const [ox, oy] of [[-r, -r], [r, -r], [-r, r], [r, r]]) {
    if (blocked(Math.floor((x + ox) / TILE), Math.floor((y + oy) / TILE))) return true;
  }
  for (const b of roomState.blocks) {
    if (Math.abs(x - (b.x * TILE + 16)) < r + 13 && Math.abs(y - (b.y * TILE + 16)) < r + 13) return true;
  }
  return false;
}
function tryPush(b, dx, dy) {
  let nx = b.x, ny = b.y;
  if (Math.abs(dx) > Math.abs(dy)) nx += Math.sign(dx); else ny += Math.sign(dy);
  if (nx < 0 || ny < 0 || nx >= COLS || ny >= ROWS) return false;
  if (blocked(nx, ny)) return false;
  if (roomState.blocks.some(o => o !== b && o.x === nx && o.y === ny)) return false;
  b.x = nx; b.y = ny;
  if (tileAt(nx, ny) === 'R' && !roomState.rosetteDone) { roomState.rosetteDone = true; findSecret('sec_push_rosette'); }
  return true;
}
function moveWithPush(dx, dy) {
  const r = 10;
  const nx = player.x + dx, ny = player.y + dy;
  if (!collides(nx, ny, r)) { player.x = nx; player.y = ny; return; }
  for (const b of roomState.blocks) {
    if (Math.abs(nx - (b.x * TILE + 16)) < r + 13 && Math.abs(ny - (b.y * TILE + 16)) < r + 13) {
      if (tryPush(b, dx, dy) && !collides(nx, ny, r)) { player.x = nx; player.y = ny; return; }
    }
  }
  if (!collides(nx, player.y, r)) player.x = nx;
  if (!collides(player.x, ny, r)) player.y = ny;
}
function checkExits() {
  const tx = Math.floor(player.x / TILE), ty = Math.floor(player.y / TILE);
  for (const ex of currentRoom.exits || []) {
    if (ex.x === tx && ex.y === ty) { loadRoom(ex.targetRoom, ex.targetX, ex.targetY); return; }
  }
}
function findSecret(id) {
  if (secretsFound.has(id)) return;
  secretsFound.add(id);
  const s = (currentRoom.secrets || []).find(s => s.id === id);
  if (s && s.flag) flags.add(s.flag);
  toast('Secret found: ' + (s ? s.label : id));
  secretChime();
}
function openChest(c) {
  if (c.opened) return;
  if (c.hidden && !flags.has(c.revealFlag)) { toast('Sealed — find the way in'); return; }
  c.opened = true;
  if (c.rewardBlade && !unlockedBlades.includes(c.rewardBlade)) { unlockedBlades.push(c.rewardBlade); toast('Blade unlocked: ' + c.rewardBlade); }
  player.dinars += 50;
  chime(523.25, 0.4, 'triangle', 0.12);
}
function switchBlade(b) {
  if (unlockedBlades.includes(b)) { blade = b; toast('Blade: ' + b); }
  else toast('Locked — defeat a boss or open a chest');
}
function fire() {
  const lv = chargeTime >= 1.0 ? 3 : chargeTime >= 0.4 ? 2 : 1;
  const cost = [0, 5, 12][lv - 1];
  if (player.mp < cost) { toast('Not enough MP'); return; }
  player.mp -= cost;
  projectiles.push({ x: player.x, y: player.y, dx: player.facing.x, dy: player.facing.y, lv, blade, speed: [8, 9, 10][lv - 1], life: 90 });
  chime(HIJAZ[lv + 1] || 440, 0.3, 'sawtooth', 0.08);
}
function interact() {
  if (dialogueOpen) { closeDialogue(); return; }
  let best = null, bd = 48;
  for (const n of roomState.npcs) {
    const d = Math.hypot(player.x - (n.x * TILE + 16), player.y - (n.y * TILE + 16));
    if (d < bd) { bd = d; best = { type: 'npc', obj: n }; }
  }
  for (const c of roomState.chests) {
    const d = Math.hypot(player.x - (c.x * TILE + 16), player.y - (c.y * TILE + 16));
    if (d < bd) { bd = d; best = { type: 'chest', obj: c }; }
  }
  if (!best) return;
  if (best.type === 'chest') openChest(best.obj);
  else openDialogue(best.obj);
}
function openDialogue(npc) {
  const enc = encounters[npc.encounterId];
  if (!enc) return;
  dialogueOpen = true;
  dlgBox.style.display = 'block';
  dlgSpeaker.textContent = enc.speaker;
  dlgText.innerHTML = enc.line + '<br><br>' + enc.options.map((o, i) => `<button class="opt" data-i="${i}">${i + 1}. ${o.label}</button>`).join('');
  dlgBox.querySelectorAll('.opt').forEach(btn => btn.addEventListener('click', () => chooseOption(enc, +btn.dataset.i)));
}
function chooseOption(enc, i) {
  const o = enc.options[i];
  trust += o.trust_delta;
  toast(o.reaction);
  closeDialogue();
}
function closeDialogue() { dialogueOpen = false; dlgBox.style.display = 'none'; }

window.addEventListener('keydown', e => {
  keys[e.code] = true;
  if (e.code === 'Space' || e.code === 'KeyJ') { if (!charging && !dialogueOpen) { charging = true; chargeTime = 0; } e.preventDefault(); }
  if (e.code === 'KeyE') interact();
  if (e.code === 'KeyM') minimap = !minimap;
  if (e.code === 'Digit1') switchBlade('wind');
  if (e.code === 'Digit2') switchBlade('water');
  if (e.code === 'Digit3') switchBlade('flame');
  if (e.code === 'Digit4') switchBlade('resonance');
  if (e.code === 'Escape') closeDialogue();
});
window.addEventListener('keyup', e => {
  keys[e.code] = false;
  if (e.code === 'Space' || e.code === 'KeyJ') { if (charging) { fire(); charging = false; chargeTime = 0; } }
});

function update(dt) {
  if (dialogueOpen) return;
  let dx = 0, dy = 0;
  if (keys['ArrowLeft'] || keys['KeyA']) dx -= 1;
  if (keys['ArrowRight'] || keys['KeyD']) dx += 1;
  if (keys['ArrowUp'] || keys['KeyW']) dy -= 1;
  if (keys['ArrowDown'] || keys['KeyS']) dy += 1;
  if (dx || dy) {
    const len = Math.hypot(dx, dy); dx /= len; dy /= len;
    player.facing = { x: dx, y: dy };
    moveWithPush(dx * 4.6 * dt * 60, dy * 4.6 * dt * 60);
  }
  if (charging) chargeTime += dt;
  player.mp = Math.min(player.maxMp, player.mp + dt * 2);

  for (let i = projectiles.length - 1; i >= 0; i--) {
    const p = projectiles[i];
    p.x += p.dx * p.speed; p.y += p.dy * p.speed; p.life--;
    const tx = Math.floor(p.x / TILE), ty = Math.floor(p.y / TILE);
    const t = tileAt(tx, ty);
    let dead = false;
    if (t === '#') dead = true;
    else if (t === 'C') {
      if (p.blade === 'wind' && p.lv >= 2) { roomState.shattered.add(tx + ',' + ty); findSecret('sec_cracked_wall'); }
      dead = true;
    } else if (t === '~') {
      if (p.blade === 'water' && p.lv >= 2) {
        roomState.frozen.add(tx + ',' + ty);
        const total = currentRoom.grid.join('').split('').filter(c => c === '~').length;
        if (roomState.frozen.size >= total) findSecret('sec_ice_bridge');
      } else dead = true;
    } else if (t === 'F') {
      if (p.blade === 'resonance' && p.lv >= 2) { roomState.illusionShattered.add(tx + ',' + ty); findSecret('sec_illusion_wall'); }
      dead = true;
    } else if (t === 'B') {
      const b = roomState.braziers.find(b => b.x === tx && b.y === ty);
      if (b && !b.lit && p.blade === 'flame' && p.lv >= 2) {
        b.lit = true;
        if (roomState.braziers.every(x => x.lit)) findSecret('sec_brazier_puzzle');
      }
      dead = true;
    }
    for (const e of roomState.enemies) {
      if (e.hp <= 0) continue;
      if (Math.hypot(p.x - e.px, p.y - e.py) < 22) {
        e.hp -= [8, 14, 24][p.lv - 1];
        chime(660, 0.15, 'square', 0.08);
        particles.push({ x: p.x, y: p.y, life: 20, color: '#f0d98c' });
        if (e.hp <= 0) {
          player.xp += e.boss ? 50 : 10;
          if (e.boss && e.rewardBlade && !unlockedBlades.includes(e.rewardBlade)) { unlockedBlades.push(e.rewardBlade); toast('Blade unlocked: ' + e.rewardBlade); }
          toast(e.name + ' defeated');
          if (player.xp >= player.level * 50) { player.level++; player.maxHp += 10; player.hp = player.maxHp; toast('Level up! Lv ' + player.level); }
        }
        dead = true; break;
      }
    }
    if (dead || p.life <= 0 || p.x < 0 || p.y < 0 || p.x > W || p.y > H) projectiles.splice(i, 1);
  }

  for (const e of roomState.enemies) {
    if (e.hp <= 0) continue;
    const d = Math.hypot(player.x - e.px, player.y - e.py);
    if (d > 40 && d < 220) {
      const nx = e.px + (player.x - e.px) / d * 0.7, ny = e.py + (player.y - e.py) / d * 0.7;
      if (!blocked(Math.floor(nx / TILE), Math.floor(ny / TILE))) { e.px = nx; e.py = ny; }
    }
    if (d < 24 && e.cool <= 0) {
      player.hp -= 8; e.cool = 60;
      chime(160, 0.25, 'square', 0.12);
      toast('-8 HP');
      if (player.hp <= 0) { player.hp = player.maxHp; toast('The fountain restores you'); }
    }
    e.cool--;
  }

  for (let i = particles.length - 1; i >= 0; i--) { particles[i].life--; if (particles[i].life <= 0) particles.splice(i, 1); }
  for (let i = toasts.length - 1; i >= 0; i--) { toasts[i].life--; if (toasts[i].life <= 0) toasts.splice(i, 1); }
  checkExits();
}

function drawSprite(spr, px, py, scale) {
  if (!spr || !spr.pixels) return;
  for (let y = 0; y < spr.pixels.length; y++) {
    const row = spr.pixels[y];
    for (let x = 0; x < row.length; x++) {
      const ch = row[x];
      if (ch === '.' || ch === ' ') continue;
      ctx.fillStyle = COLORS[ch] || '#fff';
      ctx.fillRect(px + x * scale, py + y * scale, scale, scale);
    }
  }
}

function render() {
  ctx.clearRect(0, 0, W, H);
  const t = performance.now() / 1000;
  ctx.fillStyle = '#e8dcc0'; ctx.fillRect(0, 0, W, H);
  for (let y = 0; y < ROWS; y++) for (let x = 0; x < COLS; x++) {
    const tile = tileAt(x, y);
    const px = x * TILE, py = y * TILE;
    if (tile === '#') {
      ctx.fillStyle = '#162d54'; ctx.fillRect(px, py, TILE, TILE);
      ctx.strokeStyle = '#d4af37'; ctx.lineWidth = 1;
      ctx.strokeRect(px + 2.5, py + 2.5, TILE - 5, TILE - 5);
    } else {
      ctx.strokeStyle = 'rgba(199,154,99,.35)'; ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px + 4, py + 4); ctx.lineTo(px + 10, py + 4); ctx.lineTo(px + 4, py + 10);
      ctx.moveTo(px + TILE - 4, py + TILE - 4); ctx.lineTo(px + TILE - 10, py + TILE - 4); ctx.lineTo(px + TILE - 4, py + TILE - 10);
      ctx.stroke();
      if (tile === '~') {
        ctx.fillStyle = '#22559c'; ctx.fillRect(px, py, TILE, TILE);
        ctx.fillStyle = 'rgba(46,184,166,.5)';
        const off = Math.sin(t * 3 + x + y) * 4;
        ctx.fillRect(px + 4, py + 10 + off, TILE - 8, 3);
        ctx.fillRect(px + 8, py + 20 - off, TILE - 16, 3);
      } else if (tile === 'I') {
        ctx.fillStyle = '#bfe8f0'; ctx.fillRect(px, py, TILE, TILE);
        ctx.strokeStyle = '#fff'; ctx.strokeRect(px + 3.5, py + 3.5, TILE - 7, TILE - 7);
      } else if (tile === 'C') {
        ctx.fillStyle = '#6b4a6e'; ctx.fillRect(px, py, TILE, TILE);
        ctx.strokeStyle = '#e8dcc0'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(px + 6, py + 4); ctx.lineTo(px + 14, py + 14); ctx.lineTo(px + 10, py + 26);
        ctx.moveTo(px + 14, py + 14); ctx.lineTo(px + 26, py + 18); ctx.stroke();
      } else if (tile === 'R') {
        ctx.fillStyle = '#d9c9a3'; ctx.fillRect(px, py, TILE, TILE);
        ctx.strokeStyle = '#8a6d3b'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(px + 16, py + 16, 9, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.arc(px + 16, py + 16, 4, 0, Math.PI * 2); ctx.stroke();
      } else if (tile === 'F') {
        ctx.fillStyle = 'rgba(46,184,166,.25)'; ctx.fillRect(px, py, TILE, TILE);
        ctx.strokeStyle = `rgba(240,217,140,${0.4 + 0.4 * Math.sin(t * 5 + x)})`; ctx.lineWidth = 2;
        ctx.strokeRect(px + 2, py + 2, TILE - 4, TILE - 4);
      } else if (tile === 'D') {
        ctx.fillStyle = '#d4af37'; ctx.fillRect(px + 4, py + 2, TILE - 8, TILE - 4);
        ctx.fillStyle = '#162d54'; ctx.fillRect(px + 8, py + 8, TILE - 16, TILE - 8);
      }
    }
  }
  // braziers
  for (const b of roomState.braziers) {
    const px = b.x * TILE + 16, py = b.y * TILE + 16;
    ctx.fillStyle = '#8a6d3b'; ctx.fillRect(px - 8, py - 2, 16, 10);
    if (b.lit) {
      const g = ctx.createRadialGradient(px, py - 6, 2, px, py - 6, 18);
      g.addColorStop(0, 'rgba(240,138,60,.9)'); g.addColorStop(1, 'rgba(240,138,60,0)');
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(px, py - 6, 18, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#f08a3c'; ctx.beginPath(); ctx.arc(px, py - 6, 5 + Math.sin(t * 8) * 1.5, 0, Math.PI * 2); ctx.fill();
    } else {
      ctx.fillStyle = '#3a2c1a'; ctx.beginPath(); ctx.arc(px, py - 4, 4, 0, Math.PI * 2); ctx.fill();
    }
  }
  // blocks
  for (const b of roomState.blocks) {
    const px = b.x * TILE + 16, py = b.y * TILE + 16;
    ctx.fillStyle = '#c9b48a'; ctx.fillRect(px - 12, py - 12, 24, 24);
    ctx.strokeStyle = '#8a6d3b'; ctx.strokeRect(px - 12.5, py - 12.5, 25, 25);
    ctx.fillStyle = '#8a6d3b'; ctx.fillRect(px - 4, py - 4, 8, 8);
  }
  // chests
  for (const c of roomState.chests) {
    if (c.hidden && !flags.has(c.revealFlag) && !c.opened) continue;
    const px = c.x * TILE + 16, py = c.y * TILE + 16;
    ctx.fillStyle = c.opened ? '#5a4a2a' : '#a8763a'; ctx.fillRect(px - 10, py - 8, 20, 16);
    ctx.strokeStyle = '#d4af37'; ctx.strokeRect(px - 10.5, py - 8.5, 21, 17);
    ctx.fillStyle = '#d4af37'; ctx.fillRect(px - 2, py - 2, 4, 4);
  }
  // NPCs
  for (const n of roomState.npcs) {
    const px = n.x * TILE + 16, py = n.y * TILE + 16;
    ctx.fillStyle = '#22559c'; ctx.beginPath(); ctx.arc(px, py - 4, 8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#e0b184'; ctx.beginPath(); ctx.arc(px, py - 10, 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#f0d98c'; ctx.font = '9px Georgia'; ctx.textAlign = 'center';
    ctx.fillText(n.name || 'NPC', px, py + 16);
  }
  // enemies
  for (const e of roomState.enemies) {
    if (e.hp <= 0) continue;
    ctx.fillStyle = e.boss ? '#6b1f2a' : '#3a2c4a';
    ctx.beginPath(); ctx.arc(e.px, e.py, e.boss ? 13 : 10, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#d4af37'; ctx.stroke();
    ctx.fillStyle = '#f0d98c'; ctx.font = '8px Georgia'; ctx.textAlign = 'center';
    ctx.fillText(e.name || 'foe', e.px, e.py - 16);
    ctx.fillStyle = '#162d54'; ctx.fillRect(e.px - 12, e.py + 12, 24, 4);
    ctx.fillStyle = '#39a86b'; ctx.fillRect(e.px - 12, e.py + 12, 24 * Math.max(0, e.hp / e.maxHp), 4);
  }
  // projectiles
  for (const p of projectiles) {
    ctx.fillStyle = BLADE_COLOR[p.blade] || '#fff';
    ctx.beginPath(); ctx.arc(p.x, p.y, 4 + p.lv * 2, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,.7)'; ctx.stroke();
  }
  // particles
  for (const p of particles) {
    ctx.globalAlpha = p.life / 20;
    ctx.fillStyle = p.color; ctx.fillRect(p.x - 2, p.y - 2, 4, 4);
    ctx.globalAlpha = 1;
  }
  // player
  const spr = sprites && sprites.player_wayfarer;
  const px = player.x - 18, py = player.y - 18;
  if (charging) {
    const lv = chargeTime >= 1.0 ? 3 : chargeTime >= 0.4 ? 2 : 1;
    const g = ctx.createRadialGradient(player.x, player.y, 4, player.x, player.y, 26 + lv * 8);
    g.addColorStop(0, BLADE_COLOR[blade] + 'cc'); g.addColorStop(1, BLADE_COLOR[blade] + '00');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(player.x, player.y, 26 + lv * 8, 0, Math.PI * 2); ctx.fill();
  }
  if (spr) drawSprite(spr, px, py, 3);
  else { ctx.fillStyle = '#22559c'; ctx.beginPath(); ctx.arc(player.x, player.y, 10, 0, Math.PI * 2); ctx.fill(); }

  // HUD
  ctx.fillStyle = 'rgba(6,15,43,.85)'; ctx.fillRect(0, 0, W, 30);
  ctx.fillStyle = '#d4af37'; ctx.font = 'bold 12px Georgia'; ctx.textAlign = 'left';
  ctx.fillText(currentRoom.title || currentRoom.id, 8, 19);
  ctx.fillStyle = '#e9e2cf'; ctx.font = '11px Georgia';
  ctx.fillText(`HP ${Math.max(0, Math.round(player.hp))}/${player.maxHp}  MP ${Math.round(player.mp)}/${player.maxMp}  Lv${player.level}  ${player.dinars}d`, 8, 44);
  ctx.fillStyle = '#f0d98c';
  ctx.fillText('Blades: ' + unlockedBlades.join(',') + '  |  Secrets: ' + secretsFound.size + '  |  ' + fps + ' FPS', 8, 58);
  // charge bar
  if (charging) {
    const lv = chargeTime >= 1.0 ? 3 : chargeTime >= 0.4 ? 2 : 1;
    ctx.fillStyle = '#162d54'; ctx.fillRect(W - 130, 8, 120, 12);
    ctx.fillStyle = BLADE_COLOR[blade]; ctx.fillRect(W - 128, 10, 116 * Math.min(1, chargeTime / 1.0), 8);
    ctx.fillStyle = '#f0d98c'; ctx.font = '10px Georgia'; ctx.textAlign = 'right';
    ctx.fillText('Lv' + lv, W - 8, 30);
  }
  // toasts
  ctx.textAlign = 'center'; ctx.font = '12px Georgia';
  toasts.slice(-3).forEach((tt, i) => {
    ctx.globalAlpha = Math.min(1, tt.life / 60);
    ctx.fillStyle = '#f0d98c'; ctx.fillText(tt.msg, W / 2, H - 60 - i * 18);
    ctx.globalAlpha = 1;
  });
  // minimap
  if (minimap) {
    ctx.fillStyle = 'rgba(6,15,43,.9)'; ctx.fillRect(W - 150, 64, 142, 100);
    ctx.strokeStyle = '#d4af37'; ctx.strokeRect(W - 150.5, 63.5, 143, 101);
    world.rooms.forEach((r, i) => {
      const mx = W - 140 + (i % 3) * 44, my = 74 + Math.floor(i / 3) * 28;
      ctx.fillStyle = visited.has(r.id) ? (r.id === currentRoom.id ? '#d4af37' : '#22559c') : '#162d54';
      ctx.fillRect(mx, my, 36, 20);
      ctx.strokeStyle = '#d4af37'; ctx.strokeRect(mx + .5, my + .5, 35, 19);
    });
  }
}

function loop(now) {
  const dt = Math.min(0.05, (now - lastT) / 1000); lastT = now;
  fps = Math.round(1 / Math.max(dt, 0.001));
  frame++;
  update(dt);
  render();
  requestAnimationFrame(loop);
}

window.__qandilState = () => ({
  room: currentRoom ? currentRoom.id : null,
  unlockedBlades: [...unlockedBlades],
  roomsCount: world && world.rooms ? world.rooms.length : 0,
  secretsFound: secretsFound.size
});

Promise.all([
  fetch('./data/world_rooms.json').then(r => r.json()),
  fetch('./data/sprites.json').then(r => r.json()),
  fetch('./data/encounters.json').then(r => r.json())
]).then(([w, s, e]) => {
  world = w; sprites = s; encounters = e;
  loadRoom(world.start.room, world.start.x, world.start.y);
  requestAnimationFrame(loop);
}).catch(err => {
  console.error('Failed to load data', err);
});
})();
