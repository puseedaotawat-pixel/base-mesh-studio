// Finds the figures in a picture by their outline: where the head, neck, crotch and soles are.
// Needs a plain background.

const DIFFERENT = 45;  // colour distance (largest channel) between figure and background
const FAINT = 22;      // the same where well lit skin comes close to the background (hanging arms)

function solidMap(img) {
  const w = img.naturalWidth, h = img.naturalHeight;
  const g = Object.assign(document.createElement('canvas'), { width: w, height: h }).getContext('2d', { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const d = g.getImageData(0, 0, w, h).data;
  // Background: the median of the picture's border
  const border = [[], [], []];
  for (let x = 0; x < w; x++) for (const y of [0, 1, h - 2, h - 1]) for (let i = 0; i < 3; i++) border[i].push(d[(y * w + x) * 4 + i]);
  const bg = border.map((v) => v.sort((a, b) => a - b)[v.length >> 1]);
  const solid = new Uint8Array(w * h), faint = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const far = Math.max(...bg.map((v, j) => Math.abs(d[i * 4 + j] - v)));
    solid[i] = d[i * 4 + 3] > 128 && far > DIFFERENT ? 1 : 0;
    faint[i] = d[i * 4 + 3] > 128 && far > FAINT ? 1 : 0;
  }
  return { w, h, solid, faint, d };
}

/** Figures that share columns, because a hand or hair of one reaches past the edge of the next, with ground between them:
 *  a box each, with a map (`alone`) of that figure only. */
function apart(map, box) {
  const { w, h, solid, faint } = map, [x0, y0, x1, y1] = box, number = new Int32Array(w * h), parts = [];
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    if (!solid[y * w + x] || number[y * w + x]) continue;
    const n = parts.length + 1, b = [x, y, x + 1, y + 1], todo = [y * w + x];
    number[y * w + x] = n;
    while (todo.length) {
      const i = todo.pop(), px = i % w, py = (i - px) / w;
      b[0] = Math.min(b[0], px); b[1] = Math.min(b[1], py); b[2] = Math.max(b[2], px + 1); b[3] = Math.max(b[3], py + 1);
      for (const [qx, qy] of [[px - 1, py], [px + 1, py], [px, py - 1], [px, py + 1]]) {
        const j = qy * w + qx;
        if (qx >= x0 && qx < x1 && qy >= y0 && qy < y1 && solid[j] && !number[j]) { number[j] = n; todo.push(j); }
      }
    }
    parts.push(b);
  }
  const height = (b) => b[3] - b[1], most = Math.max(...parts.map(height));
  const tall = parts.filter((b) => height(b) > 0.7 * most && b[2] - b[0] > 0.1 * height(b));
  if (tall.length < 2) return [box];
  // A loose piece goes with the figure it lies in, or next to
  const away = (p, q) => Math.max(q[0] - p[0], p[2] - q[2], 0) * 1e4 + Math.abs(q[0] + q[2] - p[0] - p[2]);
  const owner = parts.map((p) => tall.includes(p) ? p : tall.reduce((a, b) => away(p, b) < away(p, a) ? b : a));
  return tall.map((t) => {
    const own = { ...map, solid: solid.slice(), faint: faint.slice() }, b = [...t];
    parts.forEach((p, i) => { if (owner[i] === t) p.forEach((v, k) => { b[k] = (k < 2 ? Math.min : Math.max)(b[k], v); }); });
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const n = number[y * w + x];
      if (!n || owner[n - 1] === t) continue;
      own.solid[y * w + x] = 0;
      for (let q = Math.max(0, y - 2); q <= Math.min(h - 1, y + 2); q++) own.faint.fill(0, q * w + Math.max(0, x - 2), q * w + Math.min(w, x + 3));
    }
    for (let i = 0; i < w * h; i++) if (own.solid[i]) own.faint[i] = 1;
    return Object.assign(b, { alone: own });
  });
}

/** Separate figures, left to right: groups of columns with something in them. */
function figures(map) {
  const { w, h, solid } = map, out = [];
  let start = -1;
  for (let x = 0; x <= w; x++) {
    let n = 0;
    if (x < w) for (let y = 0; y < h; y++) n += solid[y * w + x];
    if (n > 1 && start < 0) start = x;
    if (n <= 1 && start >= 0) {
      let y0 = h, y1 = 0;
      for (let y = 0; y < h; y++) {
        let m = 0;
        for (let q = start; q < x; q++) m += solid[y * w + q];
        if (m > 1) { y0 = Math.min(y0, y); y1 = y + 1; }
      }
      if (y1 - y0 > h * 0.4) out.push(...apart(map, [start, y0, x, y1]));
      start = -1;
    }
  }
  return out;
}

/** One figure's outline: runs of solid pixels per row and per column. */
class Shape {
  constructor(map, box) { this.map = map; this.box = box; }
  runs(fixed, from, to, at) {
    const out = [];
    for (let i = from, start = -1; i <= to; i++) {
      const on = i < to && at(i);
      if (on && start < 0) start = i;
      if (!on && start >= 0) { if (i - start > 1) out.push([start, i]); start = -1; }
    }
    return out;
  }
  row(y, solid = this.map.solid) {
    const { w, h } = this.map; y = Math.min(h - 1, Math.max(0, Math.floor(y)));
    return this.runs(y, this.box[0], this.box[2], (x) => solid[y * w + x]);
  }
  column(x) {
    const { w, solid } = this.map; x = Math.min(w - 1, Math.max(0, Math.floor(x)));
    return this.runs(x, this.box[1], this.box[3], (y) => solid[y * w + x]);
  }
  /** Share of red, green and blue at a point: shadows do not change it. */
  hue(x, y) {
    const i = (Math.floor(y) * this.map.w + Math.floor(x)) * 4, [r, g, b] = this.map.d.slice(i, i + 3), n = r + g + b || 1;
    return [r / n, g / n, b / n];
  }
  extent(y) { const r = this.row(y); return r.length ? [r[0][0], r.at(-1)[1]] : null; }
}

function frontFacts(s) {
  const [x0, y0, x1, y1] = s.box, tall = y1 - y0;
  // The middle: of the crown and forehead, where nothing sticks out
  const rows = [];
  for (let y = y0 + Math.round(tall * 0.02); y < y0 + tall * 0.08; y++) { const e = s.extent(y); if (e) rows.push((e[0] + e[1]) / 2); }
  const zero = rows.sort((a, b) => a - b)[rows.length >> 1];
  const width = (y) => { const r = s.row(y).find(([a, b]) => a <= zero && b >= zero); return r ? r[1] - r[0] : 0; };
  // Down the head to its widest row, then to the narrowest rows before the shoulders
  let widest = 0, first = y0, last = y0, least = Infinity, left = x1, right = x0;
  for (let y = y0; y < y0 + tall * 0.5; y++) {
    const e = s.extent(y), n = e ? e[1] - e[0] : 0;
    if (n > widest && least < widest * 0.8) break;
    if (n > widest) { widest = n; least = Infinity; }
    if (n < least) { least = n; first = y; }
    if (n <= least + 1) last = y;
  }
  const neck = Math.round((first + last) / 2);
  for (let y = y0; y < neck; y++) { const e = s.extent(y); if (e) { left = Math.min(left, e[0]); right = Math.max(right, e[1]); } }
  // From the soles up, the first row that is solid in the middle
  let crotch = y1 - 1;
  while (crotch > neck && !width(crotch)) crotch--;
  return { box: s.box, crown: y0, neck, crotch: crotch + 1, sole: y1, zero, left, right };
}

function sideFacts(s, front) {
  const [, y0, , y1] = s.box;
  // The arm hides the neck in this view: take the heights from the front
  const row = (y) => y0 + (y - front.crown) * (y1 - y0) / (front.sole - front.crown);
  const neck = Math.round(row(front.neck)), crotch = Math.round(row(front.crotch));
  let left = Infinity, right = 0;
  for (let y = y0; y < neck; y++) { const e = s.extent(y); if (e) { left = Math.min(left, e[0]); right = Math.max(right, e[1]); } }
  const at = s.extent(neck), foot = s.extent(y1 - (y1 - y0) * 0.02), shin = s.extent(y1 - (y1 - y0) * 0.12);
  const middle = (e) => (e[0] + e[1]) / 2;
  return { box: s.box, crown: y0, neck, crotch, sole: y1, zero: middle(at), left, right,
    facing: middle(foot) >= middle(shin) ? 1 : -1 };
}

/** The front and the side view's outline. `views`: where they stand in the picture if that is known (`zero`, a column). */
export function measure(images, views) {
  const out = {};
  const maps = images.front.src === images.side.src ? [solidMap(images.front)] : [solidMap(images.front), solidMap(images.side)];
  const found = maps.map(figures), width = (b) => b[2] - b[0];
  const known = (list, v) => list.find((b) => b[0] <= views?.[v]?.zero && views[v].zero < b[2]);
  // Together in one picture: the arms make the front view wide; a back view may follow
  const side = known(found.at(-1), 'side') ?? (found.length === 1 ? [...found[0]].sort((a, b) => width(a) - width(b))[0] : found[1][0]);
  const others = found[0].filter((b) => b !== side), front = known(others, 'front') ?? others[0];
  if (front) { out.front = new Shape(front.alone ?? maps[0], front); out.front.facts = frontFacts(out.front); }
  if (front && side) { out.side = new Shape(side.alone ?? maps.at(-1), side); out.side.facts = sideFacts(out.side, out.front.facts); }
  return out;
}
