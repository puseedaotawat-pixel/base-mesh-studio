// Marking page. All positions are pixels of the character's own picture.
import { measure } from './measure.js';
import { fitStyle } from './fit.js';

const $ = (id) => document.getElementById(id);
const HEAD = { 'X-Sculpt': '1' };
const VIEWS = ['front', 'side'];
// Inside Base Mesh Studio: one character, chosen and saved by the window round this page
const EMBED = new URLSearchParams(location.search).get('embed');
const COLOR = { mark: '#ff3b5c', guess: '#ff9d2e' };
const BONES = {
  front: [['neck', 'shoulder', 'elbow', 'wrist', 'fingertip'], ['crotch', 'knee', 'ankle']],
  side: [['neck', 'shoulder'], ['knee', 'ankle']],
};
const LABEL = {
  heads_tall: 'สูงกี่หัว', ear_to_ear_per_head: 'หูถึงหู / หัว', eye_spacing_per_head: 'ระยะตาดำ / หัว',
  mouth_width_per_head: 'ปากกว้าง / หัว', eye_level_in_head: 'ระดับตา (0 = ยอดหัว)', eye_height_per_head: 'ตาสูง / หัว',
  shoulder_width_per_height: 'ข้อไหล่ / สูง', waist_width_per_height: 'เอว / สูง', hip_width_per_height: 'สะโพก / สูง',
  arm_span_per_height: 'ช่วงแขน / สูง', leg_per_height: 'ขา / สูง',
};

let POINTS = [], characters = {}, styles = {};
let id = '', c = null, images = {}, shapes = {}, active = '', dirty = false, history = [], drag = null, mouse = null;
const cam = { front: { k: 1, x: 0, y: 0 }, side: { k: 1, x: 0, y: 0 } };
const canvases = Object.fromEntries([...document.querySelectorAll('canvas')].map((e) => [e.dataset.view, e]));

const spec = (key) => POINTS.find((p) => p.key === key);
const slots = (p, view) => view === 'side' ? (p.side ? ['side'] : [])
  : p.front === 'pair' ? ['left', 'right'] : p.front === 'middle' ? ['middle'] : [];
const viewOf = (slot) => slot === 'side' ? 'side' : 'front';
const allSlots = (p) => [...slots(p, 'front'), ...slots(p, 'side')];
const missing = (p) => allSlots(p).filter((s) => !c.points[p.key]?.[s]);
const round = (n) => Math.round(n * 10) / 10;

async function api(path, body) {
  const raw = body instanceof Blob;
  const r = await fetch(`/api/${path}`, body === undefined ? {} : { method: 'POST', headers: HEAD, body: raw ? body : JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error ?? `HTTP ${r.status}`);
  return data;
}

let toastTimer;
function toast(text) {
  $('toast').textContent = text;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 3500);
}

// ---------------------------------------------------------------- state

function remember() {
  history.push(JSON.stringify(c));
  if (history.length > 200) history.shift();
}

function changed() {
  dirty = true;
  refresh();
  scheduleCheck();
}

function undo() {
  if (!history.length) return;
  c = JSON.parse(history.pop());
  changed();
}

function setPoint(key, slot, x, y) {
  const p = (c.points[key] ??= {});
  p[slot] = [round(x), round(y)];
  const other = { left: 'right', right: 'left' }[slot];
  if (other && $('mirror').checked) p[other] = [round(2 * c.views.front.zero - x), round(y)];
}

/** The next empty place, in the list's order, starting at the active point. */
function nextEmpty() {
  const from = Math.max(0, POINTS.findIndex((p) => p.key === active));
  return [...POINTS.slice(from), ...POINTS.slice(0, from)].find((p) => missing(p).length)?.key;
}

const emptySlot = (view) => {
  const p = spec(active);
  return p && slots(p, view).find((s) => !c.points[p.key]?.[s]);
};

// ---------------------------------------------------------------- loading

async function picture(name, file) {
  const img = new Image();
  img.src = `/image/${name}/${encodeURIComponent(file)}`;
  await img.decode();
  return img;
}

async function open(name) {
  const data = structuredClone(characters[name]);
  const loaded = {};
  for (const v of VIEWS) loaded[v] = await picture(name, data.views[v].image);
  id = name; c = data; images = loaded; history = []; dirty = false;
  $('character').value = name;
  shapes = measure(images, c.views);
  fillMeasures();
  if (styles[c.style]) $('style').value = c.style;
  active = nextEmpty() ?? POINTS[0].key;
  zoom('body');
  refresh();
  scheduleCheck();
}

/** Outline facts are kept with the points: a style needs them to be fitted to another picture. */
function fillMeasures() {
  for (const v of VIEWS) {
    if (!shapes[v]) { toast(`หาเส้นขอบใน${v === 'front' ? 'ภาพหน้า' : 'ภาพข้าง'}ไม่เจอ — ยังมาร์กเองได้`); continue; }
    c.views[v].measure = shapes[v].facts;
    c.views[v].zero ??= shapes[v].facts.zero;
  }
  c.views.side.facing ??= shapes.side?.facts.facing ?? 1;
  for (const v of VIEWS) c.views[v].zero ??= images[v].naturalWidth / 2;
}

function fill(select, entries, first) {
  select.replaceChildren(...(first ? [new Option(first, '')] : []), ...entries.map(([v, t]) => new Option(t, v)));
}

function lists() {
  fill($('character'), Object.entries(characters).map(([k, v]) => [k, v.title]));
  const s = Object.entries(styles).map(([k, v]) => [k, v.title]);
  fill($('style'), s);
  fill($('newStyle'), s, 'มาร์กเองทั้งหมด');
  $('apply').disabled = !s.length;
}

// ---------------------------------------------------------------- panels

function refresh() {
  const next = active && spec(active);
  const guide = $('guide');
  const empty = next && missing(next);
  guide.textContent = !next ? '' : empty.length
    ? `คลิกวาง ${next.id}. ${next.name} ใน${viewOf(empty[0]) === 'front' ? 'ภาพหน้า' : 'ภาพข้าง'}`
    : nextEmpty() ? 'ยังเหลือจุดที่ไม่ได้มาร์ก — เลือกจากรายการ' : 'มาร์กครบแล้ว — ลากจุดเพื่อแก้ หรือกดลูกศรเพื่อขยับทีละ 0.5 px';
  const nodes = [];
  for (const [group, title] of [['head', 'ศีรษะ'], ['body', 'ร่างกาย']]) {
    const h = document.createElement('h2');
    h.textContent = title;
    nodes.push(h);
    for (const p of POINTS.filter((q) => q.group === group)) {
      const b = document.createElement('button');
      b.className = `point${p.key === active ? ' on' : ''}${p.estimated ? ' guess' : ''}`;
      const [n, t, s] = ['b', 'span', 'i'].map((e) => document.createElement(e));
      const left = missing(p).length, all = allSlots(p).length;
      n.textContent = p.id; t.textContent = p.name; s.textContent = left ? `${all - left}/${all}` : '✓';
      s.className = left ? 'todo' : '';
      b.append(n, t, s);
      b.onclick = () => { active = p.key; reveal(p.key); refresh(); };
      nodes.push(b);
    }
  }
  const top = $('points').parentElement.scrollTop;
  $('points').replaceChildren(...nodes);
  $('points').parentElement.scrollTop = top;
  $('save').disabled = !dirty;
  $('undo').disabled = !history.length;
  if (document.activeElement !== $('height')) $('height').value = c.height;
  if (document.activeElement !== $('zero')) $('zero').value = c.views.front.zero;
  $('facing').textContent = `ภาพข้างหัน${c.views.side.facing > 0 ? 'ขวา →' : 'ซ้าย ←'}`;
  draw();
}

let checkTimer, checkRun = 0;
function scheduleCheck() {
  clearTimeout(checkTimer);
  checkTimer = setTimeout(async () => {
    const run = ++checkRun;
    try {
      const r = await api('check', c);
      if (run === checkRun) showCheck(r);
    } catch (e) { toast(e.message); }
  }, 150);
}

function showCheck({ check, proportions }) {
  // Unmarked points are in the list on the left already: one line is enough here
  const todo = check.filter((q) => q.level === 'missing');
  if (todo.length) check = [...check.filter((q) => q.level !== 'missing'), { ...todo[0], text: `ยังมาร์กไม่ครบ ${todo.length} จุด` }];
  const rows = check.map((q) => {
    const b = document.createElement('button');
    b.className = `issue ${q.level}`;
    b.textContent = q.text;
    b.onclick = () => { active = q.key; reveal(q.key); refresh(); };
    return b;
  });
  if (!rows.length) {
    const p = document.createElement('div');
    p.className = 'fine';
    p.textContent = '✓ ไม่พบปัญหา';
    rows.push(p);
  }
  $('check').replaceChildren(...rows);
  $('proportions').replaceChildren(...Object.entries(proportions).map(([k, v]) => {
    const tr = document.createElement('tr');
    for (const t of [LABEL[k] ?? k, v.toFixed(2)]) tr.insertCell().textContent = t;
    return tr;
  }));
}

// ---------------------------------------------------------------- view

function frame(view, [x0, y0, x1, y1]) {
  const e = canvases[view], m = cam[view];
  const w = e.clientWidth, h = e.clientHeight;
  m.k = Math.min(w / (x1 - x0), h / (y1 - y0)) * 0.94;
  m.x = w / 2 - (x0 + x1) / 2 * m.k;
  m.y = h / 2 - (y0 + y1) / 2 * m.k;
}

function zoom(what) {
  for (const v of VIEWS) {
    const f = shapes[v]?.facts, img = images[v];
    if (!f) { frame(v, [0, 0, img.naturalWidth, img.naturalHeight]); continue; }
    const [x0, y0, x1, y1] = f.box, mid = (f.left + f.right) / 2, head = f.neck - f.crown;
    const wide = (a, b) => { const half = (b - a) * 0.55; return [mid - half, a, mid + half, b]; };
    frame(v, {
      body: [x0, y0, x1, y1],
      face: [f.left, f.crown + head * 0.3, f.right, f.neck],
      torso: wide(f.neck - head * 0.1, f.crotch + head * 0.1),
      legs: wide(f.crotch, y1),
    }[what]);
  }
  draw();
}

/** Bring a point on screen if it is outside. */
function reveal(key) {
  for (const v of VIEWS) {
    const s = slots(spec(key), v).find((q) => c.points[key]?.[q]);
    if (!s) continue;
    const m = cam[v], e = canvases[v], [x, y] = c.points[key][s];
    const px = x * m.k + m.x, py = y * m.k + m.y;
    if (px < 20 || px > e.clientWidth - 20) m.x = e.clientWidth / 2 - x * m.k;
    if (py < 20 || py > e.clientHeight - 20) m.y = e.clientHeight / 2 - y * m.k;
  }
}

/** The same height above the soles, in the other view's rows. */
function sameLevel(view, y) {
  const row = (v, key) => c.points[key]?.[v === 'front' ? 'middle' : 'side']?.[1];
  const other = view === 'front' ? 'side' : 'front';
  const [a0, a1, b0, b1] = [row(view, 'crown'), row(view, 'sole'), row(other, 'crown'), row(other, 'sole')];
  if ([a0, a1, b0, b1].some((n) => n === undefined) || a1 === a0) return null;
  return { view: other, y: b0 + (y - a0) * (b1 - b0) / (a1 - a0) };
}

function draw() {
  if (!c) return;
  let level = null;
  if (drag?.slot && drag.moved) level = sameLevel(drag.view, c.points[drag.key][drag.slot][1]);
  else if (mouse && emptySlot(mouse.view)) level = sameLevel(mouse.view, mouse.y);
  for (const v of VIEWS) {
    const e = canvases[v], g = e.getContext('2d'), m = cam[v], d = devicePixelRatio;
    if (e.width !== Math.round(e.clientWidth * d) || e.height !== Math.round(e.clientHeight * d)) {
      e.width = Math.round(e.clientWidth * d); e.height = Math.round(e.clientHeight * d);
    }
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, e.clientWidth, e.clientHeight);
    g.imageSmoothingEnabled = m.k < 4;
    const img = images[v];
    g.drawImage(img, m.x, m.y, img.naturalWidth * m.k, img.naturalHeight * m.k);
    const at = ([x, y]) => [x * m.k + m.x, y * m.k + m.y];
    const path = (list, color, dash = []) => {
      g.beginPath(); g.setLineDash(dash); g.strokeStyle = color; g.lineWidth = 1.5;
      list.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...at(p)));
      g.stroke(); g.setLineDash([]);
    };
    if (v === 'front') path([[c.views.front.zero, 0], [c.views.front.zero, img.naturalHeight]], '#0008', [4, 6]);
    if (level?.view === v) path([[0, level.y], [img.naturalWidth, level.y]], '#00c853', [6, 4]);
    for (const chain of BONES[v]) for (const s of v === 'side' ? ['side'] : ['left', 'right']) {
      const list = chain.map((k) => c.points[k]?.[s] ?? c.points[k]?.middle).filter(Boolean);
      if (list.length > 1) path(list, '#ffffffb0');
    }
    if (v === 'front') for (const s of ['left', 'right']) socket(g, at, m.k, s);
    // The active point comes last, on top, but takes its label's place first
    const taken = [], order = [...POINTS.filter((p) => p.key !== active), spec(active)];
    for (const paint of [false, true]) for (const p of paint ? order : [...order].reverse()) for (const s of slots(p, v)) {
      const q = c.points[p.key]?.[s];
      if (q) (paint ? mark : label)(g, at(q), p, p.key === active, s, taken);
    }
    if (drag?.slot && drag.moved && drag.view === v) loupe(g, e, img, c.points[drag.key][drag.slot], at);
  }
}

/** The eye socket follows from the eye's four corners; it is shown, not marked. */
function socket(g, at, k, s) {
  const [o, i, t, b] = ['eye_outer', 'eye_inner', 'eye_top', 'eye_bottom'].map((q) => c.points[q]?.[s]);
  if (!(o && i && t && b)) return;
  g.beginPath(); g.setLineDash([5, 4]); g.strokeStyle = COLOR.guess; g.lineWidth = 1.5;
  g.ellipse(...at([(o[0] + i[0]) / 2, (t[1] + b[1]) / 2]), Math.abs(o[0] - i[0]) / 2 * 1.25 * k, Math.abs(b[1] - t[1]) / 2 * 1.25 * k, 0, 0, 7);
  g.stroke(); g.setLineDash([]);
}

function mark(g, [x, y], p, on, slot) {
  g.beginPath(); g.arc(x, y, on ? 6 : 4, 0, 7);
  g.fillStyle = p.estimated ? COLOR.guess : COLOR.mark; g.fill();
  g.lineWidth = on ? 2.5 : 1.2; g.strokeStyle = '#fff'; g.stroke();
}

/** A label that would cover another one is left out: zoom in to see it. */
function label(g, [x, y], p, on, slot, taken) {
  if (!$('labels').checked) return;
  g.font = '600 11px system-ui';
  const w = g.measureText(p.id).width, tx = slot === 'left' ? x - w - 10 : x + 8;
  if (taken.some(([a, b, n]) => tx < a + n + 6 && a < tx + w + 6 && Math.abs(b - y) < 15)) return;
  taken.push([tx, y, w]);
  g.fillStyle = '#fffd'; g.fillRect(tx - 2, y - 17, w + 4, 13);
  g.fillStyle = g.strokeStyle = '#a80024'; g.fillText(p.id, tx, y - 6.5);
}

function loupe(g, e, img, [x, y], at) {
  const r = 64, k = Math.max(8, cam.front.k * 3), [px, py] = at([x, y]);
  const cx = px > e.clientWidth / 2 ? r + 10 : e.clientWidth - r - 10;
  const cy = py > e.clientHeight / 2 ? r + 34 : e.clientHeight - r - 10;
  g.save(); g.beginPath(); g.arc(cx, cy, r, 0, 7); g.clip();
  g.fillStyle = '#000'; g.fillRect(cx - r, cy - r, 2 * r, 2 * r);
  g.imageSmoothingEnabled = false;
  g.drawImage(img, cx - x * k, cy - y * k, img.naturalWidth * k, img.naturalHeight * k);
  g.strokeStyle = COLOR.mark; g.lineWidth = 1; g.beginPath();
  g.moveTo(cx - r, cy); g.lineTo(cx + r, cy); g.moveTo(cx, cy - r); g.lineTo(cx, cy + r); g.stroke();
  g.restore();
  g.strokeStyle = '#fff'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.stroke();
}

// ---------------------------------------------------------------- input

function hit(view, px, py) {
  const m = cam[view];
  let best = null, near = 11;
  for (const p of POINTS) for (const s of slots(p, view)) {
    const q = c.points[p.key]?.[s];
    if (!q) continue;
    // The active point wins where several lie on top of each other
    const d = Math.hypot(q[0] * m.k + m.x - px, q[1] * m.k + m.y - py) - (p.key === active ? 3 : 0);
    if (d < near) { near = d; best = { key: p.key, slot: s }; }
  }
  return best;
}

for (const view of VIEWS) {
  const e = canvases[view], m = cam[view];
  const place = (ev) => { const r = e.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  e.addEventListener('pointerdown', (ev) => {
    if (!c || drag) return;
    const [px, py] = place(ev);
    const h = ev.button === 0 ? hit(view, px, py) : null;
    drag = { view, px, py, startX: px, startY: py, button: ev.button, moved: false, ...h };
    if (h) {
      const q = c.points[h.key][h.slot];
      drag.grab = [q[0] * m.k + m.x - px, q[1] * m.k + m.y - py];
      // While a point waits to be placed here, a plain click places it, even next to another
      drag.placing = !!emptySlot(view);
      if (!drag.placing) { active = h.key; refresh(); }
    }
    e.setPointerCapture(ev.pointerId);
  });
  e.addEventListener('pointermove', (ev) => {
    if (!c) return;
    const [px, py] = place(ev);
    mouse = { view, x: (px - m.x) / m.k, y: (py - m.y) / m.k };
    if (drag) {
      if (!drag.moved && Math.hypot(px - drag.startX, py - drag.startY) > 3) {
        drag.moved = true;
        if (drag.slot) { remember(); active = drag.key; }
      }
      if (drag.moved && drag.slot) {
        setPoint(drag.key, drag.slot, (px + drag.grab[0] - m.x) / m.k, (py + drag.grab[1] - m.y) / m.k);
      } else if (drag.moved) {
        m.x += px - drag.px; m.y += py - drag.py;
      }
      drag.px = px; drag.py = py;
    }
    draw();
  });
  e.addEventListener('pointerup', () => {
    if (!drag) return;
    const d = drag;
    drag = null;
    if (d.slot && d.moved) return changed();
    if ((!d.slot || d.placing) && !d.moved && d.button === 0) {
      const slot = emptySlot(view);
      if (slot) {
        remember();
        setPoint(active, slot, (d.px - m.x) / m.k, (d.py - m.y) / m.k);
        if (!missing(spec(active)).length) active = nextEmpty() ?? active;
        return changed();
      }
    }
    draw();
  });
  e.addEventListener('pointercancel', () => { drag = null; draw(); });
  e.addEventListener('pointerleave', () => { mouse = null; if (!drag) draw(); });
  e.addEventListener('contextmenu', (ev) => ev.preventDefault());
  e.addEventListener('wheel', (ev) => {
    ev.preventDefault();
    const [px, py] = place(ev), k = Math.min(40, Math.max(0.1, m.k * Math.exp(-ev.deltaY * 0.0015)));
    m.x = px - (px - m.x) * k / m.k; m.y = py - (py - m.y) * k / m.k; m.k = k;
    draw();
  }, { passive: false });
}

let nudged = 0;
addEventListener('keydown', (ev) => {
  if (!c || document.querySelector('dialog[open]')) return;
  const mod = ev.ctrlKey || ev.metaKey;
  if (mod && ev.code === 'KeyS') { ev.preventDefault(); save(); return; }
  if (ev.target.closest('input:not([type=checkbox]), select')) return;
  if (mod && ev.code === 'KeyZ') { ev.preventDefault(); undo(); return; }
  const step = { ArrowLeft: [-0.5, 0], ArrowRight: [0.5, 0], ArrowUp: [0, -0.5], ArrowDown: [0, 0.5] }[ev.key];
  // Arrow keys move the point in the view under the mouse
  const slot = step && mouse && slots(spec(active), mouse.view).find((s) => c.points[active]?.[s]);
  if (slot) {
    ev.preventDefault();
    if (Date.now() - nudged > 800) remember();
    nudged = Date.now();
    const [x, y] = c.points[active][slot], n = ev.shiftKey ? 10 : 1;
    setPoint(active, slot, x + step[0] * n, y + step[1] * n);
    changed();
  }
});

// ---------------------------------------------------------------- buttons

async function save() {
  try {
    const sent = JSON.stringify(c);
    await api(`character/${id}`, c);
    characters[id] = JSON.parse(sent);
    dirty = JSON.stringify(c) !== sent;
    refresh();
    toast('บันทึกแล้ว');
    return true;
  } catch (e) { toast(`บันทึกไม่ได้: ${e.message}`); return false; }
}

/** The points of a figure with hair and clothes on, read by Base Mesh Studio; nothing if it cannot. */
async function readDressed(name) {
  const [front, side] = await Promise.all(VIEWS.map(async (v) => (await fetch(images[v].src)).blob()));
  const two = c.views.front.image !== c.views.side.image;
  return api(`read/${name}/${front.size}`, new Blob(two ? [front, side] : [front])).catch(() => ({}));
}

async function applyStyle(name) {
  const seen = EMBED && c.dressed ? await readDressed(name) : {};
  if (seen.unread) return toast(seen.unread);
  if (!seen.points && (!shapes.front || !shapes.side)) return toast('หาเส้นขอบในภาพไม่เจอ จึงวางตามสไตล์ไม่ได้ — มาร์กเองแทน');
  remember();
  if (seen.points) {
    for (const v of VIEWS) Object.assign(c.views[v], seen.views[v]);
    shapes = measure(images, c.views);
  }
  c.points = seen.points ?? fitStyle(styles[name], c, shapes, POINTS);
  c.style = name;
  active = POINTS[0].key;
  changed();
  toast('วางจุดแล้ว — ตรวจแล้วลากแก้จุดที่ไม่ตรง (Ctrl+Z ย้อนกลับ)');
}

$('save').onclick = save;
$('undo').onclick = undo;
$('apply').onclick = () => applyStyle($('style').value);
$('clear').onclick = () => { remember(); c.points = {}; active = POINTS[0].key; changed(); toast('ล้างจุดแล้ว (Ctrl+Z ย้อนกลับ)'); };
$('labels').onchange = draw;
$('height').onchange = () => { const v = +$('height').value; if (v >= 0.1 && v <= 10) { remember(); c.height = v; changed(); } else refresh(); };
$('zero').onchange = () => { const v = $('zero').value; if (v !== '') { remember(); c.views.front.zero = +v; changed(); } };
$('facing').onclick = () => { remember(); c.views.side.facing *= -1; changed(); };
for (const b of document.querySelectorAll('[data-zoom]')) b.onclick = () => zoom(b.dataset.zoom);
$('character').onchange = async () => {
  const name = $('character').value;
  if (dirty && !confirm('ยังไม่ได้บันทึก จะทิ้งการแก้ไขไหม?')) { $('character').value = id; return; }
  await open(name).catch((e) => toast(e.message));
};
addEventListener('beforeunload', (e) => { if (dirty && !EMBED) e.preventDefault(); });
if (EMBED) {
  document.body.classList.add('embed');
  addEventListener('message', async (e) => {
    if (e.origin !== location.origin || e.source !== parent || e.data?.sculpt !== 'save') return;
    parent.postMessage({ sculpt: !dirty || await save() ? 'saved' : 'failed' }, location.origin);
  });
}
new ResizeObserver(draw).observe($('views'));

$('new').onclick = () => {
  if (dirty) return toast('บันทึกตัวละครนี้ก่อน');
  $('newError').textContent = '';
  $('newDialog').showModal();
};
$('newCancel').onclick = () => $('newDialog').close();
$('newDialog').querySelector('form').onsubmit = async (ev) => {
  ev.preventDefault();
  const name = $('newId').value, side = $('newSide').files[0], style = $('newStyle').value;
  try {
    if (characters[name]) throw new Error('มีตัวละครชื่อนี้แล้ว');
    const front = (await api(`image/${name}/${side ? 'front' : 'image'}`, $('newFront').files[0])).file;
    const other = side ? (await api(`image/${name}/side`, side)).file : front;
    characters[name] = { format: 'sculpt-character', version: 1, title: $('newTitle').value, style: style || null,
      height: +$('newHeight').value, views: { front: { image: front }, side: { image: other } }, points: {} };
    await open(name);
    lists();
    $('character').value = name;
    $('newDialog').close();
    ev.target.reset();
    if (style) { $('style').value = style; applyStyle(style); }
    history = [];
    dirty = true;
    refresh();
  } catch (e) { $('newError').textContent = e.message; if (id !== name) delete characters[name]; }
};

$('saveStyle').onclick = () => {
  if (POINTS.some((p) => missing(p).length)) return toast('ต้องมาร์กให้ครบทุกจุดก่อนเก็บเป็นสไตล์');
  $('styleError').textContent = '';
  $('styleDialog').showModal();
};
$('styleCancel').onclick = () => $('styleDialog').close();
$('styleDialog').querySelector('form').onsubmit = async (ev) => {
  ev.preventDefault();
  const name = $('styleId').value;
  if (styles[name] && !confirm(`มีสไตล์ ${name} แล้ว จะเขียนทับไหม?`)) return;
  try {
    const { views, points, height } = structuredClone(c);
    for (const v of VIEWS) delete views[v].image;
    styles[name] = await api(`style/${name}`, { format: 'sculpt-style', version: 1, title: $('styleTitle').value, from: id, height, views, points });
    if (c.style !== name) { remember(); c.style = name; dirty = true; }
    lists();
    $('character').value = id;
    $('style').value = name;
    $('styleDialog').close();
    refresh();
    toast('เก็บสไตล์แล้ว');
  } catch (e) { $('styleError').textContent = e.message; }
};

const all = await api('all');
POINTS = all.points; characters = all.characters; styles = all.styles;
lists();
const first = EMBED ?? Object.keys(characters)[0];
if (first) await open(first).catch((e) => toast(e.message));
else $('newDialog').showModal();
