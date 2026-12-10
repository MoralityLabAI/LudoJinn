// Qandil — Crystalis of the Golden Age (zero-dependency)
const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');
const TILE = 32, COLS = 16, ROWS = 12;
const PAL = ['#10203a','#22559c','#2eb8a6','#e6b85c','#f5ebd6','#c79a63','#39a86b','#8a4b8f','#d94f4f','#4aa3ff','#ff7a3c','#7fd4c1','#e6e6e6','#1a1a2e','#b8860b','#0f6b5c'];
const BLADES = [
  {id:'wind', name:'Wind', color:'#7fd4c1', key:'1'},
  {id:'water', name:'Water', color:'#4aa3ff', key:'2'},
  {id:'flame', name:'Flame', color:'#ff7a3c', key:'3'},
  {id:'resonance', name:'Resonance', color:'#e6b85c', key:'4'}
];
// 12 rows x 16 cols. # wall, . floor, ~ water, C cracked, R rosette, B brazier, H chest, E enemy, S start
const GRID = [
  '################',
  '#..............#',
  '#..C...........#',
  '#..............#',
  '#....~~~.......#',
  '#....~~~.......#',
  '#....~~~.......#',
  '#..............#',
  '#..R....B......#',
  '#..............#',
  '#....E....H....#',
  '################'
];
const player = {x: 1*TILE+16, y: 1*TILE+16, w: 24, h: 24, speed: 4.6, dir: 0, blade: 0, charge: 0, charging: false, beam: null, beamT: 0, hp: 100, maxHp: 100, mp: 100, maxMp: 100, iframes: 0};
const enemies = [{x: 5*TILE+16, y: 10*TILE+16, w: 22, h: 22, hp: 30, maxHp: 30, name:'Qanat Sentinel', color:'#d94f4f', dmg: 8, weakTo:'flame'}];
const chests = [{x: 11*TILE+16, y: 10*TILE+16, w: 24, h: 24, opened: false, reward: 'flame'}];
const braziers = [{x: 9*TILE+16, y: 8*TILE+16, lit: false}];
const rosettes = [{x: 3*TILE+16, y: 8*TILE+16, active: false}];
const cracked = {x: 3*TILE, y: 2*TILE, broken: false};
const keys = {};
let audio = null, lastTime = 0, frameCount = 0, fps = 60;
let msg = 'Find the flame blade.', msgT = 0;
let secretsFound = 0;

function initAudio(){ if(!audio){ try{ audio = new (window.AudioContext||window.webkitAudioContext)(); }catch(e){} } }
function chime(freq, dur, type, vol){
  if(!audio) return;
  const o = audio.createOscillator(), g = audio.createGain();
  o.type = type || 'sine'; o.frequency.value = freq;
  g.gain.setValueAtTime(vol || 0.12, audio.currentTime);
  g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + dur);
  o.connect(g); g.connect(audio.destination);
  o.start(); o.stop(audio.currentTime + dur);
}
function maqam(){ chime(392, 0.4, 'sine', 0.10); setTimeout(()=>chime(466, 0.4, 'sine', 0.10), 120); setTimeout(()=>chime(587, 0.6, 'sine', 0.10), 240); }

function tileAt(cx, cy){ if(cx<0||cy<0||cx>=COLS||cy>=ROWS) return '#'; return GRID[cy][cx]; }
function isWall(cx, cy){ const t = tileAt(cx, cy); return t === '#' || (t === 'C' && !cracked.broken) || (t === '~' && !iceBridge); }
let iceBridge = false;

function rectCollide(x, y, w, h){
  const x0 = Math.floor(x/TILE), x1 = Math.floor((x+w)/TILE), y0 = Math.floor(y/TILE), y1 = Math.floor((y+h)/TILE);
  for(let cy=y0; cy<=y1; cy++) for(let cx=x0; cx<=x1; cx++){ if(isWall(cx, cy)) return true; }
  return false;
}

function movePlayer(dx, dy){
  const nx = player.x + dx, ny = player.y + dy;
  if(!rectCollide(nx, player.y, player.w, player.h)) player.x = nx;
  if(!rectCollide(player.x, ny, player.w, player.h)) player.y = ny;
  if(dx !== 0) player.dir = dx > 0 ? 0 : 2;
  else if(dy !== 0) player.dir = dy > 0 ? 1 : 3;
}

function chargeLevel(){ if(player.charge < 0.4) return 1; if(player.charge < 1.0) return 2; return 3; }

function fireBeam(){
  const lvl = chargeLevel();
  const blade = BLADES[player.blade];
  const mpCost = lvl === 1 ? 0 : lvl === 2 ? 8 : 18;
  if(player.mp < mpCost){ msg = 'Not enough MP'; msgT = 90; return; }
  player.mp -= mpCost;
  const len = lvl === 1 ? 60 : lvl === 2 ? 110 : 170;
  const width = lvl === 1 ? 8 : lvl === 2 ? 14 : 22;
  player.beam = {x: player.x + player.w/2, y: player.y + player.h/2, dir: player.dir, len, width, color: blade.color, lvl};
  player.beamT = 18;
  maqam();
  // effects
  if(blade.id === 'wind' && lvl >= 2){
    if(!cracked.broken && Math.abs(player.x - cracked.x) < 80 && Math.abs(player.y - cracked.y) < 80){
      cracked.broken = true; secretsFound++; msg = 'Cracked wall shattered!'; msgT = 120; chime(880, 0.5, 'triangle', 0.15);
    }
  }
  if(blade.id === 'water' && lvl >= 2){
    if(!iceBridge){ iceBridge = true; secretsFound++; msg = 'Ice bridge formed!'; msgT = 120; chime(660, 0.5, 'sine', 0.15); }
  }
  if(blade.id === 'flame' && lvl >= 2){
    for(const b of braziers){ if(!b.lit && Math.abs(player.x - b.x) < 90 && Math.abs(player.y - b.y) < 90){ b.lit = true; secretsFound++; msg = 'Brazier lit!'; msgT = 120; chime(520, 0.5, 'sawtooth', 0.12); } }
  }
  if(blade.id === 'resonance' && lvl >= 2){
    for(const r of rosettes){ if(!r.active && Math.abs(player.x - r.x) < 90 && Math.abs(player.y - r.y) < 90){ r.active = true; secretsFound++; msg = 'Rosette chimed!'; msgT = 120; chime(740, 0.5, 'sine', 0.15); } }
  }
  // damage enemies in beam
  for(const e of enemies){
    if(e.hp <= 0) continue;
    const dx = e.x - player.x, dy = e.y - player.y;
    const dist = Math.hypot(dx, dy);
    if(dist < len + 30){
      let dmg = lvl === 1 ? 6 : lvl === 2 ? 14 : 26;
      if(e.weakTo === blade.id) dmg *= 2;
      e.hp -= dmg;
      if(e.hp <= 0){ msg = 'Enemy defeated!'; msgT = 120; chime(1046, 0.6, 'triangle', 0.15); }
    }
  }
}

function interact(){
  initAudio();
  for(const c of chests){
    if(!c.opened && Math.abs(player.x - c.x) < 40 && Math.abs(player.y - c.y) < 40){
      c.opened = true; secretsFound++;
      const idx = BLADES.findIndex(b => b.id === c.reward);
      if(idx >= 0) player.blade = idx;
      msg = 'Found ' + c.reward + ' blade!'; msgT = 150; maqam();
      return;
    }
  }
  msg = 'Nothing to interact with'; msgT = 60;
}

function drawTile(cx, cy, t){
  const x = cx*TILE, y = cy*TILE;
  if(t === '#'){
    ctx.fillStyle = '#1a1a2e'; ctx.fillRect(x, y, TILE, TILE);
    ctx.fillStyle = '#22559c'; ctx.fillRect(x+2, y+2, TILE-4, TILE-4);
    ctx.fillStyle = '#e6b85c'; ctx.fillRect(x+TILE/2-2, y+TILE/2-2, 4, 4);
  } else if(t === '~'){
    ctx.fillStyle = iceBridge ? '#7fd4c1' : '#22559c'; ctx.fillRect(x, y, TILE, TILE);
    ctx.fillStyle = iceBridge ? '#e6e6e6' : '#4aa3ff';
    ctx.fillRect(x+4, y+8, TILE-8, 3); ctx.fillRect(x+4, y+18, TILE-8, 3);
  } else if(t === 'C'){
    ctx.fillStyle = cracked.broken ? '#c79a63' : '#8a4b8f'; ctx.fillRect(x, y, TILE, TILE);
    if(!cracked.broken){ ctx.strokeStyle = '#f5ebd6'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x+4, y+4); ctx.lineTo(x+16, y+16); ctx.lineTo(x+8, y+28); ctx.stroke(); }
  } else {
    // girih/zellige floor
    const colors = ['#f5ebd6','#e6b85c','#2eb8a6','#c79a63','#22559c','#39a86b'];
    const c = colors[(cx*3 + cy*5) % colors.length];
    ctx.fillStyle = c; ctx.fillRect(x, y, TILE, TILE);
    ctx.fillStyle = 'rgba(16,32,58,0.25)'; ctx.fillRect(x+2, y+2, TILE-4, TILE-4);
    ctx.fillStyle = c; ctx.fillRect(x+6, y+6, TILE-12, TILE-12);
    ctx.fillStyle = '#e6b85c'; ctx.fillRect(x+TILE/2-2, y+TILE/2-2, 4, 4);
  }
}

function draw(){
  ctx.fillStyle = '#0b0e1a'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  for(let cy=0; cy<ROWS; cy++) for(let cx=0; cx<COLS; cx++) drawTile(cx, cy, GRID[cy][cx]);
  // rosettes
  for(const r of rosettes){
    ctx.fillStyle = r.active ? '#e6b85c' : '#8a4b8f';
    ctx.beginPath(); ctx.arc(r.x, r.y, 10, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#f5ebd6'; ctx.lineWidth = 2; ctx.stroke();
  }
  // braziers
  for(const b of braziers){
    ctx.fillStyle = '#1a1a2e'; ctx.fillRect(b.x-10, b.y-6, 20, 12);
    if(b.lit){ ctx.fillStyle = '#ff7a3c'; ctx.beginPath(); ctx.arc(b.x, b.y-10, 8, 0, Math.PI*2); ctx.fill(); ctx.fillStyle = '#e6b85c'; ctx.beginPath(); ctx.arc(b.x, b.y-10, 4, 0, Math.PI*2); ctx.fill(); }
  }
  // chests
  for(const c of chests){
    ctx.fillStyle = c.opened ? '#39a86b' : '#b8860b'; ctx.fillRect(c.x-12, c.y-10, 24, 20);
    ctx.fillStyle = '#f5ebd6'; ctx.fillRect(c.x-3, c.y-3, 6, 6);
  }
  // enemies
  for(const e of enemies){
    if(e.hp <= 0) continue;
    ctx.fillStyle = e.color; ctx.fillRect(e.x-11, e.y-11, 22, 22);
    ctx.fillStyle = '#f5ebd6'; ctx.fillRect(e.x-6, e.y-4, 4, 4); ctx.fillRect(e.x+2, e.y-4, 4, 4);
    ctx.fillStyle = '#1a1a2e'; ctx.fillRect(e.x-11, e.y-16, 22, 4);
    ctx.fillStyle = '#39a86b'; ctx.fillRect(e.x-11, e.y-16, 22 * (e.hp/e.maxHp), 4);
  }
  // player
  const px = player.x, py = player.y;
  ctx.fillStyle = '#f5ebd6'; ctx.fillRect(px, py, player.w, player.h);
  ctx.fillStyle = BLADES[player.blade].color; ctx.fillRect(px+4, py+4, player.w-8, player.h-8);
  ctx.fillStyle = '#1a1a2e'; ctx.fillRect(px+6, py+6, 4, 4); ctx.fillRect(px+10, py+6, 4, 4);
  // charge gauge
  if(player.charging){
    const lvl = chargeLevel();
    ctx.fillStyle = '#1a1a2e'; ctx.fillRect(px-4, py-12, player.w+8, 6);
    ctx.fillStyle = BLADES[player.blade].color; ctx.fillRect(px-4, py-12, (player.w+8) * Math.min(1, player.charge/1.0), 6);
    ctx.fillStyle = '#f5ebd6'; ctx.font = '10px Georgia'; ctx.fillText('Lv' + lvl, px+2, py-16);
  }
  // beam
  if(player.beam && player.beamT > 0){
    const b = player.beam;
    ctx.save(); ctx.translate(b.x, b.y);
    const ang = [0, Math.PI/2, Math.PI, -Math.PI/2][b.dir];
    ctx.rotate(ang);
    ctx.globalAlpha = Math.min(1, player.beamT/18);
    ctx.fillStyle = b.color; ctx.fillRect(0, -b.width/2, b.len, b.width);
    ctx.fillStyle = '#f5ebd6'; ctx.fillRect(0, -b.width/4, b.len, b.width/2);
    ctx.restore(); ctx.globalAlpha = 1;
  }
  // HUD
  ctx.fillStyle = 'rgba(11,14,26,0.85)'; ctx.fillRect(0, 0, canvas.width, 28);
  ctx.fillStyle = '#f5ebd6'; ctx.font = '12px Georgia';
  ctx.fillText('HP ' + Math.max(0, player.hp) + '/' + player.maxHp, 8, 18);
  ctx.fillText('MP ' + Math.max(0, player.mp) + '/' + player.maxMp, 90, 18);
  ctx.fillStyle = BLADES[player.blade].color; ctx.fillText('Blade: ' + BLADES[player.blade].name, 180, 18);
  ctx.fillStyle = '#e6b85c'; ctx.fillText('Secrets: ' + secretsFound, 320, 18);
  ctx.fillStyle = '#7fd4c1'; ctx.fillText('FPS ' + fps, 440, 18);
  // blade bar
  for(let i=0; i<4; i++){
    ctx.fillStyle = i === player.blade ? BLADES[i].color : '#1a1a2e';
    ctx.fillRect(8 + i*40, 384-24, 36, 18);
    ctx.fillStyle = '#f5ebd6'; ctx.font = '10px Georgia'; ctx.fillText((i+1) + ' ' + BLADES[i].name.slice(0,4), 10 + i*40, 384-11);
  }
  // message
  if(msgT > 0){ ctx.fillStyle = '#e6b85c'; ctx.font = '14px Georgia'; ctx.fillText(msg, 8, 384-32); }
}

function update(dt){
  frameCount++;
  const now = performance.now();
  if(now - lastTime > 500){ fps = Math.round(frameCount / ((now - lastTime)/1000)); frameCount = 0; lastTime = now; }
  // movement
  let dx = 0, dy = 0;
  if(keys['ArrowLeft'] || keys['a'] || keys['A']) dx -= 1;
  if(keys['ArrowRight'] || keys['d'] || keys['D']) dx += 1;
  if(keys['ArrowUp'] || keys['w'] || keys['W']) dy -= 1;
  if(keys['ArrowDown'] || keys['s'] || keys['S']) dy += 1;
  if(dx && dy){ dx *= 0.707; dy *= 0.707; }
  movePlayer(dx * player.speed, dy * player.speed);
  // charge
  if(keys[' ']){ player.charging = true; player.charge += dt / 1000; }
  else if(player.charging){ player.charging = false; fireBeam(); player.charge = 0; }
  if(player.beamT > 0) player.beamT--;
  if(msgT > 0) msgT--;
  if(player.iframes > 0) player.iframes--;
  // enemy AI: chase player slowly
  for(const e of enemies){
    if(e.hp <= 0) continue;
    const dx = player.x - e.x, dy = player.y - e.y;
    const d = Math.hypot(dx, dy);
    if(d > 4 && d < 200){
      const nx = e.x + (dx/d) * 0.8, ny = e.y + (dy/d) * 0.8;
      if(!rectCollide(nx - 11, ny - 11, 22, 22)){ e.x = nx; e.y = ny; }
    }
    if(d < 28 && player.iframes <= 0){
      player.hp -= e.dmg; player.iframes = 60; msg = 'Hit!'; msgT = 60; chime(180, 0.2, 'sawtooth', 0.12);
      if(player.hp <= 0){ player.hp = player.maxHp; msg = 'Restored by the qandil'; msgT = 120; }
    }
  }
  // regen
  if(frameCount % 30 === 0){ player.mp = Math.min(player.maxMp, player.mp + 2); player.hp = Math.min(player.maxHp, player.hp + 1); }
}

let last = 0;
function loop(t){
  const dt = Math.min(50, t - last); last = t;
  update(dt);
  draw();
  requestAnimationFrame(loop);
}

window.addEventListener('keydown', e => {
  initAudio();
  keys[e.key] = true;
  if(e.key >= '1' && e.key <= '4'){ player.blade = parseInt(e.key) - 1; chime(440 + player.blade*80, 0.15, 'sine', 0.08); }
  if(e.key === 'e' || e.key === 'E') interact();
  if(['ArrowUp','ArrowDown','ArrowLeft','ArrowRight',' '].includes(e.key)) e.preventDefault();
});
window.addEventListener('keyup', e => { keys[e.key] = false; });
window.addEventListener('blur', () => { for(const k in keys) keys[k] = false; });
requestAnimationFrame(loop);
