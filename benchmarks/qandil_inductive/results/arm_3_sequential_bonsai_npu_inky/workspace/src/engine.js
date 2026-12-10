(() => {
"use strict";
const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');
ctx.imageSmoothingEnabled = false;
const W = 512, H = 384;
const TILE = 32; // 16x12 grid
const COLS = 16, ROWS = 12;

// ---------- Data ----------
let world = null, sprites = null, encounters = null;
const FALLBACK_WORLD = {
  title: "Crystalis Golden Age",
  start: { room: "courtyard_astrolabe", x: 8, y: 1 },
  rooms: [{
    id: "courtyard_astrolabe", title: "Courtyard of the Astrolabe", region: "oasis", biome: "observatory",
    grid: [
      "################",
      "#..............#",
      "#..............#",
      "#..............#",
      "#..............#",
      "#..............D",
      "#..............#",
      "#..............#",
      "#..............#",
      "#..............#",
      "#..............#",
      "########D#######"
    ],
    exits: [], npcs: [], enemies: [], chests: [], braziers: [], blocks: [], chimes: [], secrets: []
  }]
};
async function loadJSON(path, fallback) {
  try { const r = await fetch(path); if (!r.ok) throw 0; return await r.json(); }
  catch (e) { return fallback; }
}

// ---------- Audio ----------
let AC = null;
function audio() { if (!AC) { try { AC = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) {} } return AC; }
function tone(freq, dur, type, vol, when) {
  const ac = audio(); if (!ac) return;
  const t = ac.currentTime + (when || 0);
  const o = ac.createOscillator(), g = ac.createGain();
  o.type = type || 'square'; o.frequency.setValueAtTime(freq, t);
  g.gain.setValueAtTime(vol || 0.08, t);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  o.connect(g); g.connect(ac.destination); o.start(t); o.stop(t + dur);
}
function chime() { tone(587, .18, 'sine', .12); tone(880, .25, 'sine', .10, .12); tone(1174, .3, 'sine', .08, .24); }
function slashSnd(lv) { tone(180 + lv * 120, .12, 'sawtooth', .10); tone(90 + lv * 60, .18, 'square', .06, .02); }
function hitSnd() { tone(140, .1, 'square', .09); }
function secretSnd() { chime(); tone(1568, .4, 'sine', .07, .36); }
function maqam() { // Hijaz-ish motif
  [293.66, 311.13, 369.99, 392.00, 440.00, 466.16, 523.25, 587.33].forEach((f, i) => tone(f, .22, 'triangle', .07, i * .16));
}

// ---------- State ----------
const SAVE_KEY = 'crystalis_save_v1';
const BLADES = {
  wind:      { name: 'Wind',      color: '#7ee0c2', glow: '#b8ffe9', cost: 0 },
  water:     { name: 'Water',     color: '#4db8ff', glow: '#bfe6ff', cost: 8 },
  flame:     { name: 'Flame',     color: '#ff8a3d', glow: '#ffd29b', cost: 12 },
  resonance: { name: 'Resonance', color: '#e6b85c', glow: '#ffe9a8', cost: 16 }
};
const BLADE_ORDER = ['wind', 'water', 'flame', 'resonance'];

let state = {
  room: null, px: 0, py: 0, // pixel pos
  hp: 30, maxHp: 30, mp: 40, maxMp: 40,
  xp: 0, level: 1, dinars: 0,
  blades: ['wind'], equipped: 'wind',
  seals: [], secrets: [], chestsOpened: [],
  braziersLit: [], chimesOn: [],
  iceTiles: [], // "x,y" in current room
  crackedWalls: [], // "x,y"
  blocks: {}, // id -> {x,y}
  enemies: [], // runtime
  dialogue: null, // {lines, idx, npc}
  charge: 0, charging: false, chargeDir: 'right',
  projectiles: [], particles: [], slashes: [],
  frame: 0, message: '', messageT: 0,
  secretPing: false
};

function defaultState() {
  const s = JSON.parse(JSON.stringify(state));
  return s;
}
function save() {
  try {
    const s = { room: state.room, px: state.px, py: state.py, hp: state.hp, maxHp: state.maxHp, mp: state.mp, maxMp: state.maxMp,
      xp: state.xp, level: state.level, dinars: state.dinars, blades: state.blades, equipped: state.equipped,
      seals: state.seals, secrets: state.secrets, chestsOpened: state.chestsOpened, braziersLit: state.braziersLit,
      chimesOn: state.chimesOn, iceTiles: state.iceTiles, crackedWalls: state.crackedWalls, blocks: state.blocks,
      enemies: state.enemies.filter(e => !e.dead).map(e => ({ id: e.id, x: e.x, y: e.y, hp: e.hp, maxHp: e.maxHp, boss: e.boss, name: e.name, damage: e.damage, weakTo: e.weakTo, rewardSeal: e.rewardSeal })) };
    localStorage.setItem(SAVE_KEY, JSON.stringify(s));
  } catch (e) {}
}
function load() {
  try { const raw = localStorage.getItem(SAVE_KEY); if (!raw) return false; return JSON.parse(raw); } catch (e) { return false; }
}

// ---------- World helpers ----------
function getRoom(id) { return world.rooms.find(r => r.id === id); }
function gridAt(room, x, y) {
  if (!room || y < 0 || y >= room.grid.length || x < 0 || x >= room.grid[0].length) return '#';
  return room.grid[y][x];
}
function isWalkable(room, x, y, ignoreIce) {
  const c = gridAt(room, x, y);
  if (c === '#') return false;
  if (c === 'C' && !state.crackedWalls.includes(x + ',' + y)) return false;
  if (c === '~' && !state.iceTiles.includes(x + ',' + y)) return false;
  if (c === 'F') return true; // illusion walls walkable
  if (c === 'D') return true; // exits walkable
  return true;
}
function roomSecrets(room) { return (room.secrets || []).filter(s => !state.secrets.includes(s.flag)); }

function initRoom(roomId, px, py) {
  const room = getRoom(roomId);
  if (!room) return;
  state.room = roomId;
  state.px = px * TILE + TILE / 2;
  state.py = py * TILE + TILE / 2;
  state.iceTiles = []; state.crackedWalls = [];
  state.blocks = {};
  (room.blocks || []).forEach(b => { state.blocks[b.id] = { x: b.x, y: b.y, locked: !!b.locked }; });
  state.enemies = (room.enemies || []).map(e => ({ ...e, maxHp: e.maxHp || e.hp, dead: false, flash: 0, touchCd: 0 }));
  state.projectiles = []; state.slashes = []; state.particles = [];
  state.dialogue = null; state.charge = 0; state.charging = false;
  state.secretPing = roomSecrets(room).length > 0;
}

function startGame() {
  const saved = load();
  if (saved && getRoom(saved.room)) {
    Object.assign(state, saved);
    state.projectiles = []; state.slashes = []; state.particles = []; state.dialogue = null; state.charge = 0; state.charging = false;
    state.enemies = (saved.enemies || []).map(e => ({ ...e, dead: false, flash: 0, touchCd: 0 }));
    state.secretPing = roomSecrets(getRoom(state.room)).length > 0;
  } else {
    const start = world.start || { room: world.rooms[0].id, x: 8, y: 1 };
    initRoom(start.room, start.x, start.y);
  }
}

// ---------- Input ----------
const keys = {};
window.addEventListener('keydown', e => {
  const k = e.key.toLowerCase();
  if (['arrowup','arrowdown','arrowleft','arrowright',' '].includes(k)) e.preventDefault();
  if (!keys[k]) {
    keys[k] = true;
    if (k === ' ' || k === 'j') startCharge();
    if (k >= '1' && k <= '4') switchBlade(parseInt(k) - 1);
    if (k === 'e') interact();
    if (k === 'escape') state.dialogue = null;
  }
});
window.addEventListener('keyup', e => {
  const k = e.key.toLowerCase();
  keys[k] = false;
  if (k === ' ' || k === 'j') releaseCharge();
});

function switchBlade(i) {
  const id = BLADE_ORDER[i];
  if (!id) return;
  if (state.blades.includes(id)) { state.equipped = id; tone(660, .08, 'sine', .06); }
  else { state.message = 'Blade locked — find it in a chest'; state.messageT = 2; tone(160, .15, 'square', .07); }
}

function startCharge() {
  if (state.dialogue) return;
  state.charging = true; state.charge = 0;
}
function releaseCharge() {
  if (!state.charging) return;
  state.charging = false;
  const lv = state.charge >= 1.0 ? 3 : state.charge >= 0.4 ? 2 : 1;
  fireBeam(lv);
  state.charge = 0;
}

function fireBeam(lv) {
  const blade = state.equipped;
  const def = BLADES[blade];
  const cost = lv === 1 ? 0 : lv === 2 ? def.cost : def.cost * 2;
  if (state.mp < cost) { state.message = 'Not enough MP'; state.messageT = 1.5; tone(120, .2, 'square', .08); return; }
  state.mp -= cost;
  const dir = state.chargeDir;
  const dx = dir === 'left' ? -1 : dir === 'right' ? 1 : 0;
  const dy = dir === 'up' ? -1 : dir === 'down' ? 1 : 0;
  const len = lv === 1 ? 90 : lv === 2 ? 180 : 320;
  const width = lv === 1 ? 10 : lv === 2 ? 16 : 26;
  state.projectiles.push({ x: state.px, y: state.py, dx, dy, len, width, lv, blade, life: 0.22, maxLife: 0.22 });
  state.slashes.push({ x: state.px, y: state.py, dx, dy, lv, blade, life: 0.18, maxLife: 0.18 });
  slashSnd(lv);
  // Lv2/3 effects
  if (lv >= 2) applyElementalEffect(blade, lv);
}

function applyElementalEffect(blade, lv) {
  const room = getRoom(state.room);
  const px = Math.floor(state.px / TILE), py = Math.floor(state.py / TILE);
  if (blade === 'wind') {
    // shatter cracked walls in facing direction
    const dir = state.chargeDir;
    const dx = dir === 'left' ? -1 : dir === 'right' ? 1 : 0;
    const dy = dir === 'up' ? -1 : dir === 'down' ? 1 : 0;
    for (let i = 1; i <= 4; i++) {
      const x = px + dx * i, y = py + dy * i;
      if (gridAt(room, x, y) === 'C') {
        state.crackedWalls.push(x + ',' + y);
        revealSecretAt(x, y);
        burst(x * TILE + 16, y * TILE + 16, '#7ee0c2', 14);
        chime();
      }
    }
  } else if (blade === 'water') {
    // freeze water tiles in facing direction
    const dir = state.chargeDir;
    const dx = dir === 'left' ? -1 : dir === 'right' ? 1 : 0;
    const dy = dir === 'up' ? -1 : dir === 'down' ? 1 : 0;
    for (let i = 1; i <= 5; i++) {
      const x = px + dx * i, y = py + dy * i;
      if (gridAt(room, x, y) === '~') {
        const key = x + ',' + y;
        if (!state.iceTiles.includes(key)) { state.iceTiles.push(key); burst(x * TILE + 16, y * TILE + 16, '#bfe6ff', 10); }
        revealSecretAt(x, y);
      }
    }
    if (state.iceTiles.length) chime();
  } else if (blade === 'flame') {
    // light braziers in room
    (room.braziers || []).forEach(b => {
      if (!state.braziersLit.includes(b.id)) {
        state.braziersLit.push(b.id);
        burst(b.x * TILE + 16, b.y * TILE + 16, '#ff8a3d', 12);
        chime();
      }
    });
    checkBrazierSecret(room);
  } else if (blade === 'resonance') {
    // activate chimes
    (room.chimes || []).forEach(c => {
      if (!state.chimesOn.includes(c.id)) {
        state.chimesOn.push(c.id);
        burst(c.x * TILE + 16, c.y * TILE + 16, '#e6b85c', 12);
        maqam();
      }
    });
    checkChimeSecret(room);
  }
}

function revealSecretAt(x, y) {
  const room = getRoom(state.room);
  (room.secrets || []).forEach(s => {
    if (state.secrets.includes(s.flag)) return;
    if (s.kind === 'cracked_wall' && gridAt(room, x, y) === 'C') {
      // secret revealed by breaking wall
      state.secrets.push(s.flag); state.dinars += 25; state.xp += 20;
      state.message = 'Secret: ' + s.label; state.messageT = 3; secretSnd();
    }
  });
}
function checkBrazierSecret(room) {
  const braziers = room.braziers || [];
  if (!braziers.length) return;
  const all = braziers.every(b => state.braziersLit.includes(b.id));
  if (all) {
    (room.secrets || []).forEach(s => {
      if (s.kind === 'brazier_puzzle' && !state.secrets.includes(s.flag)) {
        state.secrets.push(s.flag); state.dinars += 40; state.xp += 30;
        state.message = 'Secret: ' + s.label; state.messageT = 3; secretSnd();
      }
    });
  }
}
function checkChimeSecret(room) {
  const chimes = room.chimes || [];
  if (!chimes.length) return;
  const all = chimes.every(c => state.chimesOn.includes(c.id));
  if (all) {
    (room.secrets || []).forEach(s => {
      if (s.kind === 'chime_puzzle' && !state.secrets.includes(s.flag)) {
        state.secrets.push(s.flag); state.dinars += 40; state.xp += 30;
        state.message = 'Secret: ' + s.label; state.messageT = 3; secretSnd();
      }
    });
  }
}

function burst(x, y, color, n) {
  for (let i = 0; i < n; i++) {
    const a = Math.random() * Math.PI * 2, sp = 1 + Math.random() * 2;
    state.particles.push({ x, y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, life: 0.5 + Math.random() * 0.4, color });
  }
}

function interact() {
  const room = getRoom(state.room);
  const px = Math.floor(state.px / TILE), py = Math.floor(state.py / TILE);
  // chests
  (room.chests || []).forEach(c => {
    if (state.chestsOpened.includes(c.id)) return;
    if (Math.abs(c.x - px) <= 1 && Math.abs(c.y - py) <= 1) {
      state.chestsOpened.push(c.id);
      if (c.rewardBlade && !state.blades.includes(c.rewardBlade)) { state.blades.push(c.rewardBlade); state.message = 'Blade unlocked: ' + c.rewardBlade; }
      else if (c.rewardHeart) { state.maxHp += c.rewardHeart * 2; state.hp = Math.min(state.maxHp, state.hp + c.rewardHeart * 2); state.message = '+' + c.rewardHeart + ' Hearts'; }
      else if (c.rewardSeal) { state.seals.push(c.rewardSeal); state.message = 'Seal: ' + c.rewardSeal; }
      else { state.dinars += 30; state.message = '+30 Dinars'; }
      state.messageT = 2.5; chime();
      if (c.revealFlag && !state.secrets.includes(c.revealFlag)) { state.secrets.push(c.revealFlag); state.message = 'Secret: ' + c.revealFlag; state.messageT = 3; secretSnd(); }
    }
  });
  // NPCs
  (room.npcs || []).forEach(n => {
    if (Math.abs(n.x - px) <= 1 && Math.abs(n.y - py) <= 1) {
      const enc = (encounters && encounters.encounters) ? encounters.encounters.find(e => e.id === n.encounterId) : null;
      const lines = enc ? (enc.lines || enc.dialogue || ['Greetings, traveler.']) : ['Greetings, traveler.'];
      state.dialogue = { npc: n, lines, idx: 0 };
      tone(520, .12, 'sine', .07);
    }
  });
  // chimes manual
  (room.chimes || []).forEach(c => {
    if (Math.abs(c.x - px) <= 1 && Math.abs(c.y - py) <= 1 && !state.chimesOn.includes(c.id)) {
      state.chimesOn.push(c.id); maqam(); checkChimeSecret(room);
    }
  });
}

// ---------- Update ----------
function update(dt) {
  state.frame++;
  if (state.messageT > 0) state.messageT -= dt;
  if (state.dialogue) {
    // dialogue advances on keypress handled in keydown; nothing here
    return;
  }
  // movement
  let mx = 0, my = 0;
  if (keys['arrowleft'] || keys['a']) mx -= 1;
  if (keys['arrowright'] || keys['d']) mx += 1;
  if (keys['arrowup'] || keys['w']) my -= 1;
  if (keys['arrowdown'] || keys['s']) my += 1;
  if (mx || my) {
    const len = Math.hypot(mx, my); mx /= len; my /= len;
    state.chargeDir = Math.abs(mx) > Math.abs(my) ? (mx > 0 ? 'right' : 'left') : (my > 0 ? 'down' : 'up');
  }
  const speed = 130;
  const room = getRoom(state.room);
  const nx = state.px + mx * speed * dt;
  const ny = state.py + my * speed * dt;
  const r = 10;
  // axis-separated collision
  if (canStand(room, nx, state.py, r)) state.px = nx;
  if (canStand(room, state.px, ny, r)) state.py = ny;
  // exits
  checkExits(room);
  // charge
  if (state.charging) {
    state.charge += dt;
    if (state.charge > 1.4) state.charge = 1.4;
  }
  // MP regen
  state.mp = Math.min(state.maxMp, state.mp + 2.5 * dt);
  // projectiles
  state.projectiles.forEach(p => { p.life -= dt; p.x += p.dx * 420 * dt; p.y += p.dy * 420 * dt; });
  state.projectiles = state.projectiles.filter(p => p.life > 0);
  state.slashes.forEach(s => s.life -= dt);
  state.slashes = state.slashes.filter(s => s.life > 0);
  state.particles.forEach(p => { p.x += p.vx; p.y += p.vy; p.life -= dt; });
  state.particles = state.particles.filter(p => p.life > 0);
  // enemies
  state.enemies.forEach(e => {
    if (e.dead) return;
    if (e.flash > 0) e.flash -= dt;
    if (e.touchCd > 0) e.touchCd -= dt;
    const ex = e.x * TILE + 16, ey = e.y * TILE + 16;
    const d = Math.hypot(ex - state.px, ey - state.py);
    if (d < 26 && e.touchCd <= 0) {
      e.touchCd = 0.8;
      state.hp -= e.damage;
      hitSnd();
      burst(state.px, state.py, '#ff5a5a', 8);
      if (state.hp <= 0) { state.hp = 0; state.message = 'You have fallen... press R to revive'; state.messageT = 5; }
    }
  });
  // projectile vs enemies
  state.projectiles.forEach(p => {
    state.enemies.forEach(e => {
      if (e.dead) return;
      const ex = e.x * TILE + 16, ey = e.y * TILE + 16;
      const d = Math.hypot(ex - p.x, ey - p.y);
      if (d < 24 + p.width) {
        const weak = e.weakTo === p.blade;
        const dmg = (p.lv === 1 ? 6 : p.lv === 2 ? 12 : 22) * (weak ? 1.6 : 1);
        e.hp -= dmg; e.flash = 0.15;
        burst(ex, ey, BLADES[p.blade].color, 10);
        hitSnd();
        p.life = 0;
        if (e.hp <= 0) {
          e.dead = true;
          state.xp += e.boss ? 60 : 15;
          state.dinars += e.boss ? 80 : 12;
          if (e.rewardSeal) state.seals.push(e.rewardSeal);
          state.message = (e.boss ? 'Boss defeated: ' : 'Defeated: ') + e.name; state.messageT = 2.5;
          chime();
          checkLevelUp();
        }
      }
    });
  });
  // blocks push
  handleBlocks(room);
  // rosette secret check
  checkRosetteSecret(room);
  // save periodically
  if (state.frame % 120 === 0) save();
}

function canStand(room, x, y, r) {
  const corners = [[x - r, y - r], [x + r, y - r], [x - r, y + r], [x + r, y + r]];
  for (const [cx, cy] of corners) {
    const tx = Math.floor(cx / TILE), ty = Math.floor(cy / TILE);
    if (!isWalkable(room, tx, ty)) return false;
    // block collision
    for (const id in state.blocks) {
      const b = state.blocks[id];
      if (Math.floor(b.x) === tx && Math.floor(b.y) === ty) return false;
    }
  }
  return true;
}

function checkExits(room) {
  const px = Math.floor(state.px / TILE), py = Math.floor(state.py / TILE);
  (room.exits || []).forEach(ex => {
    if (ex.x === px && ex.y === py) {
      initRoom(ex.targetRoom, ex.targetX, ex.targetY);
      save();
    }
  });
}

function handleBlocks(room) {
  const px = Math.floor(state.px / TILE), py = Math.floor(state.py / TILE);
  for (const id in state.blocks) {
    const b = state.blocks[id];
    if (b.locked) continue;
    // player adjacent pushes
    const dx = b.x - px, dy = b.y - py;
    if (Math.abs(dx) + Math.abs(dy) === 1) {
      const nx = b.x + dx, ny = b.y + dy;
      if (isWalkable(room, nx, ny) && gridAt(room, nx, ny) !== 'R') {
        // allow pushing onto rosette
        if (gridAt(room, nx, ny) === 'R') {
          b.x = nx; b.y = ny;
          state.message = 'Block placed on rosette'; state.messageT = 2; chime();
          checkRosetteSecret(room);
        } else {
          b.x = nx; b.y = ny;
        }
      }
    }
  }
}

function checkRosetteSecret(room) {
  (room.secrets || []).forEach(s => {
    if (s.kind !== 'push_rosette' || state.secrets.includes(s.flag)) return;
    for (const id in state.blocks) {
      const b = state
