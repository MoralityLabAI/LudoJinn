// QANDIL-GYM-03 v3 — vanilla JS engine
(() => {
  'use strict';
  const W = 512, H = 384;
  const canvas = document.getElementById('game') || (() => {
    const c = document.createElement('canvas'); c.id = 'game';
    c.width = W; c.height = H; document.body.appendChild(c); return c;
  })();
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;

  let world = null, sprites = null, encounters = null;
  let currentRoom = null;
  let player = { x: 64, y: 64, w: 12, h: 16, dir: 1 };
  let unlockedBlades = ['wind'];
  let activeBlade = 'wind';
  let bladeLevels = { wind: 2, water: 1, flame: 1, resonance: 1 };
  let secretsFound = new Set();
  let exitCooldown = 0;
  let keys = {};
  let projectiles = [];
  let particles = [];
  let charge = 0;
  let modal = null;
  let minimapOpen = false;
  let frame = 0, fps = 60;
  let lastTime = performance.now();
  let rngState = 1;
  function srand() {
    rngState |= 0; rngState = (rngState + 0x6D2B79F5) | 0;
    let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function seedFromWorld() {
    const s = world && world.deterministic_seed ? world.deterministic_seed : 1;
    rngState = (s >>> 0) || 1;
  }

  // ---------- Audio (Maqam Hijaz chimes) ----------
  let actx = null;
  function audio() {
    if (!actx) { try { actx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) { actx = null; } }
    return actx;
  }
  function chime(freq, dur, type, gain) {
    const a = audio(); if (!a) return;
    const o = a.createOscillator(), g = a.createGain();
    o.type = type || 'sine'; o.frequency.value = freq;
    g.gain.setValueAtTime(gain || 0.12, a.currentTime);
    g.gain.exponentialRampToValueAtTime(0.0001, a.currentTime + (dur || 0.4));
    o.connect(g); g.connect(a.destination);
    o.start(); o.stop(a.currentTime + (dur || 0.4));
  }
  const HIJAZ = [220, 261.63, 277.18, 329.63, 392, 415.3, 466.16];
  function hijazChime(i) { chime(HIJAZ[i % HIJAZ.length], 0.5, 'triangle', 0.14); }

  // ---------- Sprites ----------
  const spriteCache = {};
  function getSprite(name) {
    if (spriteCache[name]) return spriteCache[name];
    const def = sprites && sprites.sprites ? sprites.sprites[name] : null;
    if (!def) { spriteCache[name] = null; return null; }
    const c = document.createElement('canvas');
    c.width = def.w || 16; c.height = def.h || 16;
    const g = c.getContext('2d');
    if (def.pixels) {
      const rows = def.pixels;
      for (let y = 0; y < rows.length; y++) {
        const row = rows[y];
        for (let x = 0; x < row.length; x++) {
          const ch = row[x];
          if (ch === '.' || ch === ' ') continue;
          g.fillStyle = (def.palette && def.palette[ch]) || '#ffffff';
          g.fillRect(x, y, 1, 1);
        }
      }
    } else {
      g.fillStyle = def.color || '#f7e6b5'; g.fillRect(0, 0, c.width, c.height);
    }
    spriteCache[name] = c;
    return c;
  }

  // ---------- Room loading ----------
  function loadRoom(id, tx, ty) {
    const r = world && world.rooms ? world.rooms.find(rm => rm.id === id) : null;
    if (!r) return;
    currentRoom = r;
    player.x = (tx !== undefined ? tx : (r.spawn ? r.spawn.x : 64));
    player.y = (ty !== undefined ? ty : (r.spawn ? r.spawn.y : 64));
    exitCooldown = 20; // never ping-pong through doors
    projectiles = [];
    particles = [];
    charge = 0;
  }

  // ---------- Input ----------
  window.addEventListener('keydown', e => {
    keys[e.code] = true;
    if (e.code === 'KeyS') window.__qandilSave();
    if (e.code === 'KeyL') window.__qandilLoad();
    if (e.code === 'KeyM') minimapOpen = !minimapOpen;
    if (e.code === 'KeyE' && currentRoom && currentRoom.dialogue && !modal) {
      modal = { title: currentRoom.dialogue.title || 'SweepWeave', lines: currentRoom.dialogue.lines || ['The weave hums...'] };
      hijazChime(2);
    } else if (e.code === 'KeyE' && modal) {
      modal = null;
    }
    if (e.code === 'Escape') modal = null;
    if (e.code === 'Digit2') tryUnlock('water');
    if (e.code === 'Digit3') tryUnlock('flame');
    if (e.code === 'Digit4') tryUnlock('resonance');
    if (e.code === 'KeyC') castElemental('shatter');
    if (e.code === 'Backquote') castElemental('freeze');
    if (e.code === 'KeyB') castElemental('light');
    if (e.code === 'KeyF') castElemental('dispel');
    if (e.code === 'KeyR') pushBlock();
    if (['Space','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.code)) e.preventDefault();
  });
  window.addEventListener('keyup', e => { keys[e.code] = false; });

  function tryUnlock(blade) {
    // Keys 2/3/4 switch blades ONLY if already unlocked
    if (unlockedBlades.includes(blade)) {
      activeBlade = blade;
      hijazChime(3);
    }
  }

  function castElemental(kind) {
    const need = { shatter: 'wind', freeze: 'water', light: 'flame', dispel: 'resonance' }[kind];
    if (!unlockedBlades.includes(need)) return;
    if ((bladeLevels[need] || 1) < 2) return;
    const colors = { shatter: '#9be7ff', freeze: '#7fd4ff', light: '#ffb347', dispel: '#e6b3ff' };
    projectiles.push({ x: player.x + 6, y: player.y + 8, vx: player.dir * 7, vy: 0, w: 46, h: 18, color: colors[kind], kind, life: 60 });
    hijazChime(kind === 'light' ? 5 : 1);
  }

  function pushBlock() {
    const bx = player.x + (player.dir > 0 ? 20 : -20);
    const by = player.y + 4;
    particles.push({ x: bx, y: by, vx: player.dir * 3, vy: 0, life: 40, color: '#c9a86a', w: 14, h: 14, block: true });
    hijazChime(4);
  }

  // ---------- Collision ----------
  function solidAt(x, y) {
    if (!currentRoom) return false;
    const grid = currentRoom.grid || [];
    const gx = Math.floor(x / 16), gy = Math.floor(y / 16);
    if (gy < 0 || gx < 0 || gy >= grid.length || gx >= grid[0].length) return true;
    const ch = grid[gy][gx];
    return ch === '#' || ch === 'B' || ch === 'X';
  }
  function movePlayer(dx, dy) {
    const nx = player.x + dx, ny = player.y + dy;
    if (!solidAt(nx + 2, player.y + 2) && !solidAt(nx + player.w - 2, player.y + 2) &&
        !solidAt(nx + 2, player.y + player.h - 2) && !solidAt(nx + player.w - 2, player.y + player.h - 2)) {
      player.x = nx;
    }
    if (!solidAt(player.x + 2, ny + 2) && !solidAt(player.x + player.w - 2, ny + 2) &&
        !solidAt(player.x + 2, ny + player.h - 2) && !solidAt(player.x + player.w - 2, ny + player.h - 2)) {
      player.y = ny;
    }
    player.x = Math.max(0, Math.min(W - player.w, player.x));
    player.y = Math.max(0, Math.min(H - player.h, player.y));
  }

  // ---------- Doors ----------
  function exitPixel(ex) {
    // Normalize exit coords (support pixel or grid coords)
    if (typeof ex.x === 'number' && typeof ex.y === 'number') return { x: ex.x, y: ex.y };
    const gx = (typeof ex.gx === 'number') ? ex.gx : (typeof ex.col === 'number' ? ex.col : 0);
    const gy = (typeof ex.gy === 'number') ? ex.gy : (typeof ex.row === 'number' ? ex.row : 0);
    return { x: gx * 16 + 8, y: gy * 16 + 8 };
  }
  function checkDoors() {
    if (exitCooldown > 0 || !currentRoom || !currentRoom.exits) return;
    const cx = player.x + player.w / 2, cy = player.y + player.h / 2;
    for (const ex of currentRoom.exits) {
      const p = exitPixel(ex);
      const dx = cx - p.x, dy = cy - p.y;
      if (Math.abs(dx) < 14 && Math.abs(dy) < 14) {
        loadRoom(ex.targetRoom, ex.targetX, ex.targetY);
        hijazChime(0);
        return;
      }
    }
  }

  // ---------- Secrets ----------
  function checkSecrets() {
    if (!currentRoom || !currentRoom.secrets) return;
    const cx = player.x + player.w / 2, cy = player.y + player.h / 2;
    for (const s of currentRoom.secrets) {
      if (secretsFound.has(s.id)) continue;
      if (Math.abs(cx - s.x) < 18 && Math.abs(cy - s.y) < 18) {
        secretsFound.add(s.id);
        hijazChime(6);
        if (s.blade) {
          if (!unlockedBlades.includes(s.blade)) unlockedBlades.push(s.blade);
          bladeLevels[s.blade] = Math.max(bladeLevels[s.blade] || 1, s.level || 2);
        }
      }
    }
  }

  // ---------- Update ----------
  function update() {
    frame++;
    if (exitCooldown > 0) exitCooldown--;
    const speed = 4;
    let dx = 0, dy = 0;
    if (keys['KeyA'] || keys['ArrowLeft']) { dx -= speed; player.dir = -1; }
    if (keys['KeyD'] || keys['ArrowRight']) { dx += speed; player.dir = 1; }
    if (keys['KeyW'] || keys['ArrowUp']) dy -= speed;
    if (keys['ArrowDown']) dy += speed;
    if (dx !== 0 || dy !== 0) movePlayer(dx, dy);
    // Hold Space: charge aura + wide slash wave
    if (keys['Space']) {
      charge = Math.min(60, charge + 2);
      if (charge === 60) {
        projectiles.push({ x: player.x + 6, y: player.y + 8, vx: player.dir * 6, vy: 0, w: 48, h: 22, color: '#ffe9a8', kind: 'slash', life: 50 });
        charge = 0;
        hijazChime(2);
      }
    } else {
      charge = Math.max(0, charge - 3);
    }
    for (const p of projectiles) { p.x += p.vx; p.y += p.vy; p.life--; }
    projectiles = projectiles.filter(p => p.life > 0 && p.x > -60 && p.x < W + 60);
    for (const p of particles) { p.x += p.vx; p.y += p.vy; p.life--; }
    particles = particles.filter(p => p.life > 0);
    checkDoors();
    checkSecrets();
  }

  // ---------- Render ----------
  function draw() {
    ctx.fillStyle = '#0d1b3a'; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = '#e8dcc0'; ctx.fillRect(0, 62, W, H - 62);
    if (currentRoom && currentRoom.grid) {
      const grid = currentRoom.grid;
      for (let gy = 0; gy < grid.length; gy++) {
        for (let gx = 0; gx < grid[gy].length; gx++) {
          const ch = grid[gy][gx];
          const px = gx * 16, py = 62 + gy * 16;
          if (ch === '#' || ch === 'B' || ch === 'X') {
            ctx.fillStyle = '#3a2f1d'; ctx.fillRect(px, py, 16, 16);
            ctx.fillStyle = '#5a4a2e'; ctx.fillRect(px + 2, py + 2, 12, 12);
          } else if (ch === 'S') {
            ctx.fillStyle = '#e8dcc0'; ctx.fillRect(px, py, 16, 16);
            ctx.fillStyle = '#c9a86a'; ctx.fillRect(px + 4, py + 4, 8, 8);
          }
        }
      }
    }
    if (currentRoom && currentRoom.exits) {
      for (const ex of currentRoom.exits) {
        const p = exitPixel(ex);
        ctx.fillStyle = '#1d3a6e';
        ctx.fillRect(p.x - 10, 62 + p.y - 10, 20, 20);
        ctx.fillStyle = '#f7e6b5';
        ctx.fillRect(p.x - 6, 62 + p.y - 6, 12, 12);
      }
    }
    if (currentRoom && currentRoom.secrets) {
      for (const s of currentRoom.secrets) {
        if (secretsFound.has(s.id)) continue;
        ctx.fillStyle = '#ffd76a';
        ctx.fillRect(s.x - 5, 62 + s.y - 5, 10, 10);
      }
    }
    for (const p of particles) {
      ctx.fillStyle = p.color;
      ctx.fillRect(p.x, 62 + p.y, p.w || 14, p.h || 14);
    }
    for (const p of projectiles) {
      ctx.fillStyle = p.color;
      ctx.globalAlpha = 0.9;
      ctx.fillRect(p.x, 62 + p.y, p.w, p.h);
      ctx.globalAlpha = 0.4;
      ctx.fillRect(p.x - 6, 62 + p.y + 4, p.w + 12, p.h - 8);
      ctx.globalAlpha = 1;
    }
    const spr = getSprite('player_wayfarer');
    const px = player.x, py = 62 + player.y;
    if (charge > 0) {
      ctx.fillStyle = 'rgba(255, 230, 150, ' + (0.15 + charge / 200) + ')';
      ctx.beginPath(); ctx.arc(px + 6, py + 8, 18 + charge * 0.4, 0, Math.PI * 2); ctx.fill();
    }
    if (spr) {
      if (player.dir < 0) {
        ctx.save(); ctx.translate(px + 12, py); ctx.scale(-1, 1);
        ctx.drawImage(spr, 0, 0, 12, 16); ctx.restore();
      } else {
        ctx.drawImage(spr, px, py, 12, 16);
      }
    } else {
      ctx.fillStyle = '#2b1d0e'; ctx.fillRect(px, py, 12, 16);
      ctx.fillStyle = '#f7e6b5'; ctx.fillRect(px + 3, py + 2, 6, 5);
    }
    // HUD band (solid dark lapis, high contrast)
    ctx.fillStyle = '#08142e'; ctx.fillRect(0, 0, 512, 62);
    ctx.fillStyle = '#f7e6b5'; ctx.font = 'bold 14px monospace'; ctx.textBaseline = 'top';
    ctx.fillText('QANDIL-GYM-03', 10, 20);
    ctx.fillStyle = '#ffffff'; ctx.font = '11px monospace';
    const hp = 100, mp = 60;
    ctx.fillText('HP ' + hp + '  MP ' + mp + '  Blades: ' + unlockedBlades.join(',') + '  Secrets: ' + secretsFound.size + '  FPS: ' + fps, 10, 44);
    if (minimapOpen && world && world.rooms) {
      ctx.fillStyle = 'rgba(8,20,46,0.9)'; ctx.fillRect(W - 130, 70, 120, 110);
      ctx.strokeStyle = '#f7e6b5'; ctx.strokeRect(W - 130, 70, 120, 110);
      for (const r of world.rooms) {
        const mx = W - 120 + (r.mapX || 0) * 12, my = 80 + (r.mapY || 0) * 12;
        ctx.fillStyle = (currentRoom && r.id === currentRoom.id) ? '#ffd76a' : '#3a5a8e';
        ctx.fillRect(mx, my, 8, 8);
      }
    }
    if (modal) {
      ctx.fillStyle = 'rgba(8,20,46,0.95)'; ctx.fillRect(60, 120, 392, 140);
      ctx.strokeStyle = '#f7e6b5'; ctx.lineWidth = 2; ctx.strokeRect(60, 120, 392, 140);
      ctx.fillStyle = '#f7e6b5'; ctx.font = 'bold 16px monospace';
      ctx.fillText(modal.title, 80, 140);
      ctx.fillStyle = '#ffffff'; ctx.font = '12px monospace';
      modal.lines.forEach((ln, i) => ctx.fillText(ln, 80, 170 + i * 20));
      ctx.fillStyle = '#9fb4d8'; ctx.font = '10px monospace';
      ctx.fillText('[E] close', 80, 240);
    }
  }

  // ---------- Loop ----------
  function loop(now) {
    const dt = now - lastTime; lastTime = now;
    if (dt > 0) fps = Math.round(1000 / dt);
    update();
    draw();
    requestAnimationFrame(loop);
  }

  // ---------- Boot ----------
  async function boot() {
    try {
      const [w, s, e] = await Promise.all([
        fetch('./data/world_rooms.json').then(r => r.json()),
        fetch('./data/sprites.json').then(r => r.json()),
        fetch('./data/encounters.json').then(r => r.json())
      ]);
      world = w; sprites = s; encounters = e;
      seedFromWorld();
      currentRoom = world.rooms.find(r => r.id === world.start.room) || world.rooms[0];
      player.x = currentRoom.spawn ? currentRoom.spawn.x : 64;
      player.y = currentRoom.spawn ? currentRoom.spawn.y : 64;
      unlockedBlades = ['wind'];
      secretsFound = new Set();
      exitCooldown = 20;
      requestAnimationFrame(loop);
    } catch (err) {
      console.error('boot failed', err);
    }
  }

  // ---------- Test hooks ----------
  window.__qandilState = () => ({
    room: currentRoom ? currentRoom.id : null,
    unlockedBlades: [...unlockedBlades],
    roomsCount: world && world.rooms ? world.rooms.length : 0,
    secretsFound: secretsFound.size,
    seedHash: String(world ? (world.deterministic_seed || 0) : 0),
    px: Math.round(player.x),
    py: Math.round(player.y)
  });
  window.__qandilTestDoor = (targetRoomId) => {
    const ex = (currentRoom.exits || []).find(e => e.targetRoom === targetRoomId);
    if (!ex) return { entered: null };
    loadRoom(ex.targetRoom, ex.targetX, ex.targetY);
    return { entered: currentRoom.id };
  };
  window.__qandilSave = () => localStorage.setItem('qandil_v3_save', JSON.stringify(window.__qandilState()));
  window.__qandilLoad = () => {
    const raw = localStorage.getItem('qandil_v3_save');
    if (!raw || !world) return;
    const s = JSON.parse(raw);
    const r = world.rooms.find(rm => rm.id === s.room);
    if (r) {
      currentRoom = r;
      player.x = s.px; player.y = s.py;
      unlockedBlades = [...s.unlockedBlades];
      secretsFound = new Set(Array.from({ length: s.secretsFound }, (_, i) => 's' + i));
      exitCooldown = 20;
    }
  };

  boot();
})();
