// Marking the locks of a hairstyle on its picture: front, side and back in one image.
// Every line runs from root to tip and has a width at each point; areas are closed.
// All positions are pixels of the hair picture.
import { measure } from './measure.js';

const $ = (id) => document.getElementById(id);
const VIEWS = ['front', 'side', 'back'], VIEW_NAME = { front: 'หน้า', side: 'ข้าง', back: 'หลัง' };
const params = new URLSearchParams(location.search);
const EMBED = params.get('embed'), ID = EMBED ?? params.get('character') ?? 'anime_woman';
// width: of a new line, in head heights. flat: an open line without a width
const KINDS = {
  bang: { name: 'หน้าม้า', color: '#ffb020', width: 0.09 },
  side: { name: 'ผมปัดข้าง', color: '#7ee081', width: 0.09 },
  wisp: { name: 'ปอยข้างแก้ม', color: '#ff7ab8', width: 0.05 },
  tail: { name: 'หางม้า (ก้อนหลัก)', color: '#4c9be8', width: 0.3 },
  lock: { name: 'ปอยหางม้า', color: '#b48cff', width: 0.07 },
  tie: { name: 'ยางรัด', color: '#ff5b4a', width: 0.05 },
  hairline: { name: 'แนวไรผม', color: '#fff36b', flat: true },
  cap: { name: 'ผมที่แนบหัว (พื้นที่)', color: '#3fd0c9', flat: true, closed: true },
};

let data = {}, person = null, style = '', c = null, img = null, mask = null, bald = {}, history = [], dirty = false;
let active = null, node = -1, picked = null, drawing = null, drag = null, spare = null;
const cam = Object.fromEntries(VIEWS.map((v) => [v, { k: 1, x: 0, y: 0 }]));
const canvases = Object.fromEntries([...document.querySelectorAll('canvas')].map((e) => [e.dataset.view, e]));
const round = (n) => Math.round(n * 10) / 10;
const line = () => c?.lines.find((l) => l.id === active) ?? null;

async function api(path, body) {
  const r = await fetch(`/api/${path}`, body === undefined ? {} : { method: 'POST', headers: { 'X-Sculpt': '1' }, body: JSON.stringify(body) });
  const answer = await r.json();
  if (!r.ok) throw new Error(answer.error ?? `HTTP ${r.status}`);
  return answer;
}

let toastTimer;
function toast(text) {
  $('toast').textContent = text; $('toast').classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').classList.remove('show'), 3500);
}

async function picture(url) {
  const i = new Image();
  i.src = url;
  await i.decode();
  return i;
}

// ---------------------------------------------------------------- curves

/** The same curve as hair.py: Catmull-Rom through the points. Returns [x, y, width]. */
export function curve(p, closed = false, steps = 8) {
  const n = p.length, at = (i) => closed ? p[(i + n) % n]
    : i < 0 ? p[0].map((v, j) => 2 * v - p[1][j]) : i >= n ? p[n - 1].map((v, j) => 2 * v - p[n - 2][j]) : p[i];
  const out = [];
  for (let i = 0; i < (closed ? n : n - 1); i++) {
    const [a, b, d, e] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let q = 0; q < steps; q++) {
      const f = q / steps, v = (j) => b[j] + f * (d[j] - a[j] + f * (2 * a[j] - 5 * b[j] + 4 * d[j] - e[j] + f * (3 * (b[j] - d[j]) + e[j] - a[j]))) / 2;
      out.push([v(0), v(1), (b[2] ?? 0) + f * ((d[2] ?? 0) - (b[2] ?? 0))]);
    }
  }
  if (!closed) out.push([p[n - 1][0], p[n - 1][1], p[n - 1][2] ?? 0]);
  return out;
}

const across = (q, i) => {
  const [a, b] = [q[Math.max(0, i - 1)], q[Math.min(q.length - 1, i + 1)]], n = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  return [-(b[1] - a[1]) / n, (b[0] - a[0]) / n];
};

/** The outline of a lock (or the area itself), as a list of points. */
function shape(kind, p) {
  if (KINDS[kind].closed) return p.length > 2 ? curve(p, true) : [];
  if (KINDS[kind].flat || p.length < 2) return [];
  const q = curve(p), l = [], r = [];
  q.forEach(([x, y, w], i) => { const [a, b] = across(q, i); l.push([x + a * w / 2, y + b * w / 2]); r.push([x - a * w / 2, y - b * w / 2]); });
  return [...l, ...r.reverse()];
}

/** Handles for the width: one on each side of every point. */
function widthHandles(p) {
  const steps = 8, q = curve(p, false, steps);
  return p.map(([x, y, w], i) => { const [a, b] = across(q, i * steps), h = Math.max(w / 2, 0); return [[x + a * h, y + b * h], [x - a * h, y - b * h]]; });
}

// ---------------------------------------------------------------- the picture and the head

/** Where the bare head lies in a view: scale and shift from the points marked on both pictures. */
function fit(view) {
  const from = view === 'side' ? 'side' : 'front', v = c.views[view];
  const flip = view === 'back' ? -1 : view === 'side' ? v.facing * person.views.side.facing : 1;
  const a = [], b = [];
  for (const [key, xy] of Object.entries(v.anchors)) {
    const [name, slot] = key.split('.'), p = person.points[name]?.[slot];
    if (p) { a.push([p[0] * flip, p[1]]); b.push(xy); }
  }
  if (a.length < 2) return null;
  const mean = (q) => [0, 1].map((j) => q.reduce((s, p) => s + p[j], 0) / q.length), ma = mean(a), mb = mean(b);
  let top = 0, low = 0;
  a.forEach((p, i) => { for (const j of [0, 1]) { top += (p[j] - ma[j]) * (b[i][j] - mb[j]); low += (p[j] - ma[j]) ** 2; } });
  const k = top / low, to = ([x, y]) => [mb[0] + (x * flip - ma[0]) * k, mb[1] + (y - ma[1]) * k];
  const miss = a.map((p, i) => Math.hypot(mb[0] + (p[0] - ma[0]) * k - b[i][0], mb[1] + (p[1] - ma[1]) * k - b[i][1]));
  return { k, to, from, miss: miss.reduce((s, n) => s + n, 0) / miss.length };
}

/** Outline of the bald head in its own picture. */
function readHead(shapes) {
  for (const v of ['front', 'side']) {
    const s = shapes[v];
    if (!s) continue;
    const l = [], r = [];
    for (let y = s.facts.crown; y <= s.facts.neck; y += 2) { const e = s.extent(y); if (e) { l.push([e[0], y]); r.push([e[1], y]); } }
    bald[v] = [...l.reverse(), ...r];
  }
}

/** Which pixels are hair: nearer to the hair's colours than to skin, cloth and background. */
function readHair() {
  const w = img.naturalWidth, h = img.naturalHeight;
  const g = Object.assign(document.createElement('canvas'), { width: w, height: h }).getContext('2d', { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, w, h).data;
  const colour = (x, y) => { const i = (Math.round(y) * w + Math.round(x)) * 4; return [d[i], d[i + 1], d[i + 2]]; };
  const hair = c.samples.hair.map((p) => colour(...p)), other = c.samples.other.map((p) => colour(...p));
  // Colours in steps of 8, each looked up once
  const known = new Int8Array(32768).fill(-1);
  const near = (list, r, g, b) => Math.min(...list.map((q) => (q[0] - r) ** 2 + (q[1] - g) ** 2 + (q[2] - b) ** 2));
  const like = (i) => {
    const r = d[i] >> 3, g = d[i + 1] >> 3, b = d[i + 2] >> 3, n = r << 10 | g << 5 | b, at = [r * 8 + 4, g * 8 + 4, b * 8 + 4];
    if (known[n] < 0) known[n] = near(hair, ...at) < near(other, ...at) ? 1 : 0;
    return known[n];
  };
  const is = new Uint8Array(w * h);
  for (const v of VIEWS) {
    const [x0, y0, x1, y1] = c.views[v].box;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) is[y * w + x] = like((y * w + x) * 4);
    // Lashes have the hair's colours too
    const f = fit(v), eye = (s) => ['eye_outer', 'eye_inner', 'eye_top', 'eye_bottom'].map((q) => person.points[q]?.[s]);
    for (const s of f && v !== 'back' ? v === 'side' ? ['side'] : ['left', 'right'] : []) {
      if (eye(s).some((q) => !q)) continue;
      const [a, b, t, u] = eye(s).map(f.to), X = (a[0] + b[0]) / 2, Y = (t[1] + u[1]) / 2, rx = Math.abs(a[0] - b[0]) * 0.72, ry = Math.abs(t[1] - u[1]) * 0.8;
      for (let y = Math.floor(Y - ry); y < Y + ry; y++) for (let x = Math.floor(X - rx); x < X + rx; x++) if (((x - X) / rx) ** 2 + ((y - Y) / ry) ** 2 < 1) is[y * w + x] = 0;
    }
    // Only what hangs together with the crown: not the brows and lashes
    const seen = new Uint8Array(w * h), todo = [];
    let best = [];
    for (let y = y0; y < y1; y += 4) for (let x = x0; x < x1; x += 4) {
      if (!is[y * w + x] || seen[y * w + x]) continue;
      const part = []; todo.push(y * w + x); seen[y * w + x] = 1;
      while (todo.length) {
        const i = todo.pop(), px = i % w; part.push(i);
        for (const j of [px > x0 ? i - 1 : -1, px < x1 - 1 ? i + 1 : -1, i - w >= y0 * w ? i - w : -1, i + w < y1 * w ? i + w : -1]) if (j >= 0 && is[j] && !seen[j]) { seen[j] = 1; todo.push(j); }
      }
      if (part.length > best.length) best = part;
    }
    for (let y = y0; y < y1; y++) is.fill(0, y * w + x0, y * w + x1);
    for (const i of best) is[i] = 1;
    // Highlights and dark gaps inside the hair belong to it: small holes are filled
    seen.fill(0);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      if (is[y * w + x] || seen[y * w + x]) continue;
      const part = []; todo.push(y * w + x); seen[y * w + x] = 1;
      while (todo.length) {
        const i = todo.pop(), px = i % w; part.push(i);
        for (const j of [px > x0 ? i - 1 : -1, px < x1 - 1 ? i + 1 : -1, i - w >= y0 * w ? i - w : -1, i + w < y1 * w ? i + w : -1]) if (j >= 0 && !is[j] && !seen[j]) { seen[j] = 1; todo.push(j); }
      }
      if (part.length < 250) for (const i of part) is[i] = 1;
    }
  }
  const edge = document.createElement('canvas'); edge.width = w; edge.height = h;
  const eg = edge.getContext('2d'), e = eg.createImageData(w, h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    if (is[i] && !(is[i - 1] && is[i + 1] && is[i - w] && is[i + w])) e.data.set([0, 229, 255, 255], i * 4);
  }
  eg.putImageData(e, 0, 0);
  return { w, h, is, edge };
}

let coverTimer;
function scheduleCover() { clearTimeout(coverTimer); coverTimer = setTimeout(cover, 200); }

/** How much of the hair has a line, and how much of the lines lies outside the hair. */
function cover() {
  const { w, h, is } = mask, g = Object.assign(document.createElement('canvas'), { width: w, height: h }).getContext('2d', { willReadFrequently: true });
  for (const l of c.lines) for (const v of VIEWS) if (l[v]) { const s = shape(l.kind, l[v]); if (s.length) { g.beginPath(); s.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...p)); g.fill(); } }
  const d = g.getImageData(0, 0, w, h).data;
  spare = document.createElement('canvas'); spare.width = w; spare.height = h;
  const sg = spare.getContext('2d'), s = sg.createImageData(w, h);
  const rows = VIEWS.map((v) => {
    const [x0, y0, x1, y1] = c.views[v].box;
    let hair = 0, open = 0, out = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = y * w + x, on = d[i * 4 + 3] > 127;
      if (is[i]) { hair++; if (!on) { open++; s.data.set([255, 43, 214, 190], i * 4); } } else if (on) out++;
    }
    return [v, 1 - open / hair, out / hair, fit(v)?.miss];
  });
  sg.putImageData(s, 0, 0);
  $('cover').replaceChildren(...[['', 'มีเส้น', 'เกินขอบ', 'หัวคลาด'], ...rows.map(([v, a, b, m]) => [VIEW_NAME[v], `${(a * 100).toFixed(0)}%`, `${(b * 100).toFixed(0)}%`, m === undefined ? '–' : `${m.toFixed(1)} px`])].map((r) => {
    const tr = document.createElement('tr');
    for (const t of r) tr.insertCell().textContent = t;
    return tr;
  }));
  draw();
}

// ---------------------------------------------------------------- state

function remember() { history.push(JSON.stringify(c)); if (history.length > 200) history.shift(); }
function changed() { dirty = true; refresh(); scheduleCover(); }
function undo() {
  if (drawing) { drawing.points.pop(); if (!drawing.points.length) drawing = null; return refresh(); }
  if (!history.length) return;
  c = JSON.parse(history.pop()); node = -1;
  if (!line()) active = null;
  changed();
}

async function open(name) {
  const next = structuredClone(data[name]), loaded = await picture(`/image/${ID}/hair/${name}/${encodeURIComponent(next.image)}`);
  style = name; c = next; img = loaded; history = []; dirty = false; active = null; node = -1; drawing = null;
  mask = readHair();
  zoom('all'); refresh(); cover();
}

/** Starts a line: a new one, or the chosen one in another view. */
function begin(kind, id = null, view = null) {
  drawing = { kind, id, view, points: [] };
  if (!id) active = null;
  node = -1; refresh();
}

function finish() {
  const d = drawing;
  drawing = null;
  if (!d || d.points.length < (KINDS[d.kind].closed ? 3 : 2)) return refresh();
  remember();
  if (!KINDS[d.kind].flat) {
    const w = KINDS[d.kind].width * headHeight(d.view), n = d.points.length - 1;
    d.points = d.points.map(([x, y], i) => [x, y, round(d.kind === 'tie' ? w : i === n ? 0 : w * [0.4, 1][Math.min(i, 1)] * (i > n / 2 ? 1.5 - i / n : 1))]);
  }
  let l = d.id && c.lines.find((q) => q.id === d.id);
  if (!l) {
    let n = 1;
    while (c.lines.some((q) => q.id === `${d.kind}_${n}`)) n++;
    l = { id: `${d.kind}_${n}`, kind: d.kind, name: `${KINDS[d.kind].name} ${n}` };
    c.lines.push(l);
  }
  l[d.view] = d.points; active = l.id;
  changed();
}

const headHeight = (view) => { const f = fit(view), m = person.views[f?.from ?? 'front'].measure; return (m.neck - m.crown) * (f?.k ?? 2); };

/** The middle of the head in the front or back view: lines are mirrored there. */
const middle = (view) => fit(view)?.to([person.views.front.zero, 0])[0];

function mirrored() {
  const l = line(), made = VIEWS.filter((v) => v !== 'side' && l[v]);
  if (!made.length) return toast('เส้นนี้มีแต่ภาพข้าง จึงสะท้อนไม่ได้');
  remember();
  let n = 2;
  while (c.lines.some((q) => q.id === `${l.id}_${n}`)) n++;
  const copy = { ...structuredClone(l), id: `${l.id}_${n}`, name: `${l.name} (สะท้อน)` };
  for (const v of made) { const m = middle(v); copy[v] = l[v].map(([x, y, ...w]) => [round(2 * m - x), y, ...w]); }
  c.lines.push(copy); active = copy.id; node = -1;
  changed();
}

// ---------------------------------------------------------------- panels

function button(text, work, className = '') {
  const b = document.createElement('button');
  b.textContent = text; b.className = className; b.onclick = work;
  return b;
}

function refresh() {
  $('guide').textContent = drawing
    ? `${drawing.view ? `ภาพ${VIEW_NAME[drawing.view]}` : 'เลือกภาพ แล้ว'}คลิกจากโคนไปปลายผม · ดับเบิลคลิกหรือ Enter = จบ · Esc = ยกเลิก`
    : line() ? `${line().name}: ลากจุดเพื่อแก้` : `${c.lines.length} เส้น — คลิกปอยผมบนรูป หรือเลือกจากรายการ`;
  const nodes = [];
  for (const [kind, k] of Object.entries(KINDS)) {
    const list = c.lines.filter((l) => l.kind === kind);
    if (!list.length) continue;
    const h = document.createElement('h2');
    h.textContent = k.name; nodes.push(h);
    for (const l of list) {
      const b = button('', () => { active = l.id; node = -1; drawing = null; refresh(); }, `point${l.id === active ? ' on' : ''}`);
      const [s, t, v] = ['i', 'span', 'small'].map((e) => document.createElement(e));
      s.className = 'swatch'; s.style.background = k.color; t.textContent = l.name;
      v.textContent = VIEWS.filter((q) => l[q]).map((q) => VIEW_NAME[q]).join(' ');
      b.append(s, t, v); nodes.push(b);
    }
  }
  const top = $('lines').parentElement.scrollTop;
  $('lines').replaceChildren(...nodes);
  $('lines').parentElement.scrollTop = top;
  $('save').disabled = !dirty; $('undo').disabled = !history.length && !drawing;
  drawChosen(); draw();
}

function drawChosen() {
  const l = line(), box = $('chosen');
  if (!l) { const p = document.createElement('p'); p.textContent = 'ยังไม่ได้เลือก'; return box.replaceChildren(p); }
  const field = (text, e) => { const f = document.createElement('label'); f.append(text, e); return f; };
  const name = document.createElement('input'), kind = document.createElement('select'), k = KINDS[l.kind];
  name.value = l.name; name.maxLength = 40;
  name.onchange = () => { remember(); l.name = name.value.trim() || l.name; changed(); };
  // Only kinds of the same sort: an area has no widths
  kind.append(...Object.entries(KINDS).filter(([, q]) => !!q.flat === !!k.flat && !!q.closed === !!k.closed).map(([v, q]) => new Option(q.name, v)));
  kind.value = l.kind; kind.onchange = () => { remember(); l.kind = kind.value; changed(); };
  const more = VIEWS.map((v) => l[v]
    ? VIEWS.filter((q) => l[q]).length > 1 && button(`ลบออกจากภาพ${VIEW_NAME[v]}`, () => { remember(); delete l[v]; node = -1; changed(); })
    : button(`วาดเส้นนี้ในภาพ${VIEW_NAME[v]}ด้วย`, () => begin(l.kind, l.id, v)));
  box.replaceChildren(...[field('ชื่อ', name), field('ชนิด', kind), ...more, button('ทำสำเนาสะท้อนซ้าย–ขวา', mirrored),
    button('ลบเส้นนี้', () => { remember(); c.lines = c.lines.filter((q) => q !== l); active = null; node = -1; changed(); })].filter(Boolean));
}

// ---------------------------------------------------------------- drawing

function zoom(what) {
  if (!c) return;
  for (const v of VIEWS) {
    let [x0, y0, x1, y1] = c.views[v].box;
    const e = canvases[v], m = cam[v], h = headHeight(v);
    if (what === 'top') y1 = Math.min(y1, y0 + h * 1.15);
    if (what === 'tail') y0 = Math.max(y0, Math.min(y1 - h, y0 + h * 0.8));
    m.k = Math.min(e.clientWidth / (x1 - x0), e.clientHeight / (y1 - y0)) * 0.96;
    m.x = e.clientWidth / 2 - (x0 + x1) / 2 * m.k; m.y = e.clientHeight / 2 - (y0 + y1) / 2 * m.k;
  }
  draw();
}

function draw() {
  if (!c) return;
  for (const v of VIEWS) {
    const e = canvases[v], g = e.getContext('2d'), m = cam[v], d = devicePixelRatio, W = Math.round(e.clientWidth * d), H = Math.round(e.clientHeight * d);
    if (e.width !== W || e.height !== H) { e.width = W; e.height = H; }
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, e.clientWidth, e.clientHeight);
    const at = (p) => [p[0] * m.k + m.x, p[1] * m.k + m.y], layer = (i) => g.drawImage(i, m.x, m.y, mask.w * m.k, mask.h * m.k);
    const path = (list, close) => { g.beginPath(); list.forEach((p, i) => g[i ? 'lineTo' : 'moveTo'](...at(p))); if (close) g.closePath(); };
    layer(img);
    if ($('bare').checked && spare) layer(spare);
    if ($('outline').checked) layer(mask.edge);
    const f = fit(v);
    if ($('head').checked && f && bald[f.from]) { path(bald[f.from].map(f.to)); g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.setLineDash([5, 4]); g.stroke(); g.setLineDash([]); }
    for (const l of [...c.lines.filter((q) => q.id !== active), line()]) {
      if (!l?.[v]) continue;
      const k = KINDS[l.kind], on = l.id === active, body = shape(l.kind, l[v]);
      if (body.length) {
        path(body, true);
        if ($('fills').checked) { g.globalAlpha = k.closed ? (on ? 0.25 : 0.1) : on ? 0.45 : 0.24; g.fillStyle = k.color; g.fill(); }
        g.globalAlpha = on ? 1 : 0.75; g.strokeStyle = on ? '#fff' : k.color; g.lineWidth = on ? 1.6 : 1; g.stroke(); g.globalAlpha = 1;
      }
      if (!k.closed) { path(curve(l[v])); g.strokeStyle = k.color; g.lineWidth = on || k.flat ? 2.5 : 1.4; g.stroke(); }
      if (!on) continue;
      if (!k.flat) for (const pair of widthHandles(l[v])) for (const p of pair) { const [x, y] = at(p); g.fillStyle = '#fff'; g.fillRect(x - 3.5, y - 3.5, 7, 7); g.strokeStyle = '#000'; g.lineWidth = 1; g.strokeRect(x - 3.5, y - 3.5, 7, 7); }
      l[v].forEach((p, i) => dot(g, at(p), node === i && picked === v ? '#fff' : k.color, i ? 5 : 7));
    }
    if (drawing && (!drawing.view || drawing.view === v) && drawing.points.length) {
      path(drawing.points.length > 1 ? curve(drawing.points) : drawing.points); g.strokeStyle = KINDS[drawing.kind].color; g.lineWidth = 2.5; g.stroke();
      for (const p of drawing.points) dot(g, at(p), KINDS[drawing.kind].color, 5);
    }
    if ($('anchors').checked) for (const [key, p] of Object.entries(c.views[v].anchors)) {
      const [name, slot] = key.split('.'), q = person.points[name]?.[slot];
      if (f && q) { path([p, f.to(q)]); g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.stroke(); }
      dot(g, at(p), '#ff3b5c', 5);
    }
  }
}

function dot(g, [x, y], color, r) {
  g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = color; g.fill(); g.lineWidth = 1.6; g.strokeStyle = color === '#fff' ? '#000' : '#fff'; g.stroke();
}

// ---------------------------------------------------------------- input

/** What lies under the mouse: a head point, a handle of the chosen line, or another line. */
function hit(view, px, py) {
  const m = cam[view], away = (p) => Math.hypot(p[0] * m.k + m.x - px, p[1] * m.k + m.y - py), l = line();
  if ($('anchors').checked) for (const [key, p] of Object.entries(c.views[view].anchors)) if (away(p) < 9) return { anchor: key };
  if (l?.[view]) {
    const near = l[view].map(away), i = near.indexOf(Math.min(...near));
    if (near[i] < 9) return { id: l.id, i };
    if (!KINDS[l.kind].flat) for (const [n, pair] of widthHandles(l[view]).entries()) if (pair.some((p) => away(p) < 8)) return { id: l.id, i: n, width: true };
  }
  const x = (px - m.x) / m.k, y = (py - m.y) / m.k, g = canvases[view].getContext('2d');
  const inside = (q) => {
    const b = shape(q.kind, q[view]), to = new Path2D();
    b.forEach((p, i) => to[i ? 'lineTo' : 'moveTo'](...p));
    g.save(); g.resetTransform(); const r = b.length && g.isPointInPath(to, x, y); g.restore();
    return r;
  };
  const middleOf = (q) => Math.min(...curve(q[view], KINDS[q.kind].closed).map(away));
  const list = c.lines.filter((q) => q[view]).map((q) => [q, middleOf(q)]);
  // The nearest centre line, inside a lock or close to it; the big shapes only when nothing else is there
  const big = (q) => KINDS[q.kind].closed || q.kind === 'tail';
  const nearest = (from, wide) => from.filter(([q, d]) => d < 7 || wide(q) && inside(q)).sort((a, b) => a[1] - b[1])[0]?.[0];
  const found = nearest(list.filter(([q]) => !big(q)), (q) => !KINDS[q.kind].flat) ?? nearest(list.filter(([q]) => big(q)), (q) => q.kind === 'tail')
    ?? nearest(list, big);
  return found ? { id: found.id } : null;
}

for (const view of VIEWS) {
  const e = canvases[view], m = cam[view];
  const place = (ev) => { const r = e.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  const real = (px, py) => [round((px - m.x) / m.k), round((py - m.y) / m.k)];
  e.addEventListener('pointerdown', (ev) => {
    if (!c || drag) return;
    const [px, py] = place(ev), h = ev.button || drawing ? null : hit(view, px, py);
    drag = { view, px, py, startX: px, startY: py, button: ev.button, moved: false, hit: h, whole: ev.shiftKey && h?.id === active && !!active };
    e.setPointerCapture(ev.pointerId);
  });
  e.addEventListener('pointermove', (ev) => {
    if (!drag || drag.view !== view) return;
    const [px, py] = place(ev), h = drag.hit, dx = (px - drag.px) / m.k, dy = (py - drag.py) / m.k;
    if (!drag.moved && Math.hypot(px - drag.startX, py - drag.startY) <= 3) return;
    const edits = h?.anchor || drag.whole || h?.i !== undefined;
    if (!drag.moved) { drag.moved = true; if (edits) { remember(); if (h.i !== undefined) node = h.i; } }
    const l = line();
    if (h?.anchor) { const p = c.views[view].anchors[h.anchor]; p[0] += dx; p[1] += dy; }
    else if (drag.whole) for (const p of l[view]) { p[0] += dx; p[1] += dy; }
    else if (h?.width) { const p = l[view][h.i]; p[2] = round(2 * Math.hypot((px - m.x) / m.k - p[0], (py - m.y) / m.k - p[1])); }
    else if (h?.i !== undefined) { const p = l[view][h.i]; p[0] += dx; p[1] += dy; }
    else { m.x += px - drag.px; m.y += py - drag.py; }
    drag.px = px; drag.py = py; drag.edits = edits;
    draw();
  });
  e.addEventListener('pointerup', () => {
    if (!drag) return;
    const d = drag;
    drag = null;
    if (d.moved) {
      if (!d.edits) return draw();
      const list = d.hit.anchor ? [c.views[view].anchors[d.hit.anchor]] : line()[view];
      for (const p of list) { p[0] = round(p[0]); p[1] = round(p[1]); }
      return changed();
    }
    if (d.button) return;
    if (drawing) {
      if (drawing.view && drawing.view !== view) return toast(`กำลังวาดในภาพ${VIEW_NAME[drawing.view]}`);
      const p = real(d.px, d.py), last = drawing.points.at(-1);
      drawing.view = view;
      // The second click of a double click lands on the same place
      if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) * m.k > 4) drawing.points.push(p);
      return refresh();
    }
    if (d.hit?.anchor) return;
    active = d.hit?.id ?? null; node = d.hit?.i ?? -1;
    refresh();
  });
  e.addEventListener('dblclick', (ev) => {
    if (drawing) return finish();
    const l = line(), [px, py] = place(ev);
    if (!l?.[view]) return;
    const closed = KINDS[l.kind].closed, q = curve(l[view], closed), near = q.map((p) => Math.hypot(p[0] * m.k + m.x - px, p[1] * m.k + m.y - py)), i = near.indexOf(Math.min(...near));
    if (near[i] > 14 || i % 8 === 0) return;
    remember();
    const p = q[i].map(round);
    node = Math.floor(i / 8) + 1;
    l[view].splice(node, 0, KINDS[l.kind].flat ? p.slice(0, 2) : p);
    changed();
  });
  e.addEventListener('pointercancel', () => { drag = null; draw(); });
  e.addEventListener('contextmenu', (ev) => ev.preventDefault());
  e.addEventListener('wheel', (ev) => {
    ev.preventDefault();
    const [px, py] = place(ev), k = Math.min(30, Math.max(0.1, m.k * Math.exp(-ev.deltaY * 0.0015)));
    m.x = px - (px - m.x) * k / m.k; m.y = py - (py - m.y) * k / m.k; m.k = k;
    draw();
  }, { passive: false });
}

addEventListener('keydown', (ev) => {
  if (!c) return;
  const mod = ev.ctrlKey || ev.metaKey;
  if (mod && ev.code === 'KeyS') { ev.preventDefault(); save(); return; }
  if (ev.target.closest('input:not([type=checkbox]), select')) return;
  if (mod && ev.code === 'KeyZ') { ev.preventDefault(); undo(); return; }
  if (drawing && ev.key === 'Enter') { ev.preventDefault(); return finish(); }
  if (drawing && ev.key === 'Escape') { drawing = null; return refresh(); }
  if (ev.key === 'Delete' && line() && node >= 0) {
    // The point belongs to the view it was picked in: the one that has it chosen last
    const l = line(), v = VIEWS.find((q) => q === picked && l[q]);
    if (!v) return;
    if (l[v].length <= (KINDS[l.kind].closed ? 3 : 2)) return toast('เส้นต้องมีอย่างน้อย 2 จุด (จะลบทั้งเส้น ใช้ปุ่ม “ลบเส้นนี้”)');
    remember(); l[v].splice(node, 1); node = -1; changed();
  }
});
for (const v of VIEWS) canvases[v].addEventListener('pointerdown', () => { picked = v; }, true);

// ---------------------------------------------------------------- buttons

async function save() {
  try {
    const sent = JSON.stringify(c);
    await api(`hair/${ID}/${style}`, c);
    data[style] = JSON.parse(sent); dirty = JSON.stringify(c) !== sent;
    refresh(); toast('บันทึกแล้ว');
    return true;
  } catch (e) { toast(`บันทึกไม่ได้: ${e.message}`); return false; }
}

$('save').onclick = save;
$('undo').onclick = undo;
$('add').onclick = () => c && begin($('newKind').value);
for (const id of ['fills', 'outline', 'head', 'bare', 'anchors']) $(id).onchange = draw;
for (const b of document.querySelectorAll('[data-zoom]')) b.onclick = () => zoom(b.dataset.zoom);
$('newKind').append(...Object.entries(KINDS).map(([k, v]) => new Option(v.name, k)));
$('style').onchange = async () => {
  if (dirty && !confirm('ยังไม่ได้บันทึก จะทิ้งการแก้ไขไหม?')) { $('style').value = style; return; }
  await open($('style').value).catch((e) => toast(e.message));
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

const all = await api(`hair/${ID}`);
data = all.hair; person = all.character;
$('style').append(...Object.entries(data).map(([k, v]) => new Option(v.title, k)));
$('pick').hidden = Object.keys(data).length < 2;
const images = {};
for (const v of ['front', 'side']) images[v] = await picture(`/image/${ID}/${encodeURIComponent(person.views[v].image)}`);
readHead(measure(images, person.views));
const first = data[params.get('style')] ? params.get('style') : Object.keys(data)[0];
if (first) await open(first).catch((e) => toast(e.message)); else toast('ตัวละครนี้ยังไม่มีรูปทรงผม');
window.__hair = { cam, get marks() { return c; }, get active() { return active; } };
