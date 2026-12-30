// Moves a style's points onto another picture: heights are stretched between crown, neck,
// crotch and soles, widths by the head and by the arms, then some points snap to the outline.

const HEIGHTS = ['crown', 'neck', 'crotch', 'sole'];
const ARM = ['elbow', 'wrist', 'fingertip'];
const round = (n) => Math.round(n * 10) / 10;

function stretch(y, from, to) {
  let i = 0;
  while (i < HEIGHTS.length - 2 && y > from[HEIGHTS[i + 1]]) i++;
  const [a, b] = [HEIGHTS[i], HEIGHTS[i + 1]];
  return to[a] + (y - from[a]) * (to[b] - to[a]) / (from[b] - from[a]);
}

export function fitStyle(style, c, shapes, specs, arms = true) {
  const out = {};
  for (const p of specs) {
    const marked = style.points[p.key];
    if (!marked) continue;
    out[p.key] = {};
    for (const [slot, [x, y]] of Object.entries(marked)) {
      const view = slot === 'side' ? 'side' : 'front';
      const from = style.views[view], to = c.views[view], a = from.measure, b = shapes[view].facts, s = shapes[view];
      const flip = (from.facing ?? 1) * (to.facing ?? 1);
      let ny = stretch(y, a, b), nx;
      if (y <= a.neck) {
        const k = (b.right - b.left) / (a.right - a.left);
        nx = view === 'front' ? to.zero + (x - from.zero) * k
          : (b.left + b.right) / 2 + (x - (a.left + a.right) / 2) * k * flip;
      } else {
        let k = (b.sole - b.neck) / (a.sole - a.neck);
        if (ARM.includes(p.key)) k = (b.box[2] - b.box[0]) / (a.box[2] - a.box[0]);
        nx = to.zero + (x - from.zero) * k * flip;
      }
      [nx, ny] = snap(p.snap?.[view], s, nx, ny, to);
      out[p.key][slot] = [round(nx), round(ny)];
    }
  }
  if (arms && style.build === 'facet') anyArms(out, style, c, shapes);
  else if (arms) shoulders(out, style, c, shapes);
  return out;
}

/** The points of a character whose shoulders were placed before they were read from the
 *  picture, or null if they are fine or any point was moved by hand. */
export function newShoulders(style, c, shapes, POINTS) {
  const same = (a, b) => POINTS.every(({ key }) => Object.keys({ ...a[key], ...b[key] }).every(
    (s) => a[key]?.[s] && b[key]?.[s] && Math.hypot(a[key][s][0] - b[key][s][0], a[key][s][1] - b[key][s][1]) < 0.15));
  const next = fitStyle(style, c, shapes, POINTS);
  return !same(c.points, next) && same(c.points, fitStyle(style, c, shapes, POINTS, false)) ? next : null;
}

/** The arms of a figure whose arms hang free of the body (A-pose), or null: per side the
 *  armpit and the arm's middle line from there to the fingertips, as [from the middle, row]. */
export function hanging(s) {
  const f = s.facts, tall = f.sole - f.crown, out = {};
  for (const [side, sign] of [['left', -1], ['right', 1]]) {
    const line = [];
    let pit = null, last = null;
    for (let y = f.neck; y < f.sole; y++) {
      const far = (r) => sign < 0 ? [f.zero - r[1], f.zero - r[0]] : [r[0] - f.zero, r[1] - f.zero];
      const runs = [];
      for (const r of s.row(y, s.map.faint).map(far).sort((a, b) => a[0] - b[0])) {
        // Until the arm has left the body, a narrow gap is a flaw in the picture
        if (runs.length && r[0] - runs.at(-1)[1] < (pit ? 2 : tall * 0.009)) runs.at(-1)[1] = Math.max(r[1], runs.at(-1)[1]); else runs.push([...r]);
      }
      const body = runs.find((r) => r[0] <= 0 && r[1] > 0), arm = runs.filter((r) => r[0] > 0);
      if (!pit) {
        if (!body || !arm.length || arm.at(-1)[1] - arm.at(-1)[0] < tall * 0.02) continue;
        last = arm.at(-1);
        pit = [body[1], y];
        // Up the gap to the row where it closes
        for (let up = y - 1, gap = [body[1], last[0]]; up > f.neck; up--) {
          const on = s.row(up, s.map.faint).map(far).sort((a, b) => a[0] - b[0]), i = on.findIndex((r) => r[1] >= gap[0] - 3 && r[1] < gap[1]);
          if (i < 0 || !on[i + 1] || on[i + 1][0] <= gap[0] || on[i + 1][0] - on[i][1] > gap[1] - gap[0] + 2) break;
          gap = [on[i][1], on[i + 1][0]];
          pit = [gap[0], up];
        }
        line.push([(last[0] + last[1]) / 2, y]);
        continue;
      }
      // Below: the piece that goes on from the row above (the thumb and the legs do not)
      const next = arm.filter((r) => r[0] < last[1] + 2 && r[1] > last[0] - 2).at(-1);
      if (!next) break;
      last = next;
      line.push([(last[0] + last[1]) / 2, y]);
    }
    if (!pit || line.length < tall * 0.12) return null;
    out[side] = { pit, line };
  }
  return out;
}

/** Joints of arms at any angle, by their share of the arm in the style (hanging fingers
 *  curl: their middle line is a little longer than the way from the wrist to the tip). */
function anyArms(out, style, c, shapes) {
  const pair = ['left', 'right'], from = style.points, zero = c.views.front.zero;
  const arms = hanging(shapes.front);
  if (!arms) shoulders(out, style, c, shapes);         // level arms: shoulder and armpit
  const half = (key, i) => i ? (from[key].left[1] + from[key].right[1]) / 2 : (from[key].right[0] - from[key].left[0]) / 2;
  const far = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), old = ['shoulder', 'elbow', 'wrist', 'fingertip'].map((k) => [half(k, 0), half(k, 1)]);
  const lengths = [0, 1, 2].map((i) => far(old[i], old[i + 1]) * (arms && i === 2 ? 1.07 : 1)), full = lengths[0] + lengths[1] + lengths[2];
  const pit = [0, 1].map((i) => arms && (arms.left.pit[i] + arms.right.pit[i]) / 2);
  if (arms) {
    // The joint keeps its place from the armpit, in the measure of the upper body
    const k = (pit[1] - out.neck.middle[1]) / (half('armpit', 1) - from.neck.middle[1]);
    const joint = [pit[0] * half('shoulder', 0) / half('armpit', 0), pit[1] - (half('armpit', 1) - half('shoulder', 1)) * k];
    for (const s of pair) {
      const sign = s === 'left' ? -1 : 1;
      out.armpit[s] = [round(zero + sign * pit[0]), round(pit[1])];
      out.shoulder[s] = [round(zero + sign * joint[0]), round(joint[1])];
    }
    const a = shapes.front.facts, b = shapes.side.facts, row = b.crown + (joint[1] - a.crown) * (b.sole - b.crown) / (a.sole - a.crown);
    const e = shapes.side.extent(row), g = style.views.side, depth = (x) => (x - g.zero) * (g.facing ?? 1);
    const size = (b.sole - b.crown) / (g.measure.sole - g.measure.crown);
    out.shoulder.side = [round(Math.min(e[1], Math.max(e[0], c.views.side.zero + depth(from.shoulder.side[0]) * size * (c.views.side.facing ?? 1)))), round(row)];
    // Waist and hips: the edge of the body, not of the arm beside it
    for (const key of ['waist', 'hip']) for (const s of pair) {
      const body = shapes.front.row(Math.round(out[key][s][1]), shapes.front.map.faint).find((r) => r[0] <= zero && r[1] > zero);
      if (body) out[key][s][0] = round(body[s === 'left' ? 0 : 1]);
    }
    // Chest: below the armpit
    for (const slot of ['middle', 'side']) if (out.chest[slot][1] <= pit[1]) out.chest[slot][1] = round(pit[1] + 0.006 * (a.sole - a.crown));
  }
  for (const s of pair) {
    const sign = s === 'left' ? -1 : 1, joint = [Math.abs(out.shoulder[s][0] - zero), out.shoulder[s][1]];
    const line = arms ? arms[s].line : [[Math.abs((sign < 0 ? shapes.front.box[0] : shapes.front.box[2]) - zero), 0]];
    if (!arms) { const [r] = shapes.front.column(zero + sign * (line[0][0] - 3)); line[0][1] = r ? (r[0] + r[1]) / 2 : joint[1]; }
    const tip = line.at(-1), walk = [joint];
    if (arms) walk.push(...line.filter((p) => far(p, joint) > lengths[0] * 0.5 && p[1] < tip[1]));
    walk.push(tip);
    let total = 0;
    const along = walk.map((p, i) => total += i ? far(p, walk[i - 1]) : 0);
    const point = (t) => {
      const i = Math.max(1, along.findIndex((v) => v >= t * total)), u = (t * total - along[i - 1]) / (along[i] - along[i - 1] || 1);
      return [walk[i - 1][0] + (walk[i][0] - walk[i - 1][0]) * u, walk[i - 1][1] + (walk[i][1] - walk[i - 1][1]) * u];
    };
    for (const [key, t] of [['elbow', lengths[0] / full], ['wrist', (lengths[0] + lengths[1]) / full], ['fingertip', 1]]) {
      const [x, y] = point(t);
      out[key][s] = [round(zero + sign * x), round(y)];
    }
  }
}

/** The arms' place is read from the picture: it differs too much between bodies to be stretched. */
function shoulders(out, style, c, { front, side }) {
  const pair = ['left', 'right'], from = style.points, f = front.facts, head = f.neck - f.crown;
  if (!['neck', 'shoulder', 'armpit', 'elbow'].every((k) => out[k])) return;
  const zero = c.views.front.zero, found = {};
  for (const s of pair) {
    const [x, y] = armpit(front, out.elbow[s], zero, head) ?? out.armpit[s];
    found[s] = [Math.abs(x - zero), y];
  }
  const middle = (i) => (found.left[i] + found.right[i]) / 2, neck = out.neck.middle[1];
  const old = (key, i) => i ? (from[key].left[1] + from[key].right[1]) / 2 : (from[key].right[0] - from[key].left[0]) / 2;
  const across = middle(0) * old('shoulder', 0) / old('armpit', 0);
  const down = neck + (middle(1) - neck) * (old('shoulder', 1) - from.neck.middle[1]) / (old('armpit', 1) - from.neck.middle[1]);
  for (const s of pair) {
    const sign = s === 'left' ? -1 : 1;
    out.armpit[s] = [round(zero + sign * middle(0)), round(middle(1))];
    out.shoulder[s] = [round(zero + sign * across), round(down)];
  }
  const b = side.facts, row = (y) => b.crown + (y - f.crown) * (b.sole - b.crown) / (f.sole - f.crown);
  out.shoulder.side = [round(armColumn(side, row(down), row(middle(1)), c.views.side.facing)), round(row(down))];
}

/** Along the arm's lower edge from the elbow inwards: where it turns down into the body's side. */
function armpit(s, [x0, y0], zero, head) {
  const step = Math.sign(zero - x0), reach = Math.max(2, Math.round(head * 0.03)), low = [];
  let run = null;
  for (let x = Math.round(x0); (zero - x) * step > head * 0.15; x += step) {
    const y = run ? (run[0] + Math.min(run[1], run[0] + head * 0.5)) / 2 : y0;
    run = s.column(x).find(([a, b]) => a <= y && b >= y);
    if (!run) return null;
    low.push(run[1]);
    const n = low.length - 1;
    // Steeper than 70 degrees: past the corner, which is just before the largest step
    if (n >= reach && low[n] - low[n - reach] > 2.7 * reach) {
      let at = n;
      for (let i = n; i > n - reach; i--) if (low[i] - low[i - 1] > low[at] - low[at - 1]) at = i;
      return [x - step * (n - at + 1), low[at - 1]];
    }
  }
  return null;
}

/** Side view: the middle of the bare arm (or hand) in front of the clothes, between two rows. */
function armColumn(s, y0, y1, facing) {
  const f = s.facts, near = (p, q) => p.reduce((n, v, i) => n + Math.abs(v - q[i]), 0);
  const hue = (x, y, r) => {
    const list = [];
    for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) list.push(s.hue(x + i, y + j));
    return [0, 1, 2].map((k) => list.map((v) => v[k]).sort((a, b) => a - b)[list.length >> 1]);
  };
  const [w0, w1] = s.extent(y1 + (f.crotch - y1) * 0.45), [t0, t1] = s.extent(y1 + (f.crotch - y1) * 0.12);
  const guess = facing > 0 ? t0 + 0.36 * (t1 - t0) : t1 - 0.36 * (t1 - t0);
  const skin = hue((f.left + f.right) / 2, f.crown + (f.neck - f.crown) * 0.3, 3), suit = hue((w0 + w1) / 2, y1 + (f.crotch - y1) * 0.45, 3);
  if (near(skin, suit) < 0.04) return guess;       // nothing to tell the arm from the chest by
  const middles = [];
  for (let y = Math.round(y0); y <= y1; y++) {
    const [a, b] = s.extent(y), runs = s.runs(y, a, b, (x) => { const h = s.hue(x, y); return near(h, skin) < near(h, suit); });
    const joined = [];          // drawn lines and shadows do not part the arm
    for (const r of runs) if (joined.length && r[0] - joined.at(-1)[1] < (b - a) * 0.05) joined.at(-1)[1] = r[1]; else joined.push([...r]);
    const best = joined.filter((r) => r[1] - r[0] > (b - a) * 0.15).sort((p, q) => Math.abs(p[0] + p[1] - 2 * guess) - Math.abs(q[0] + q[1] - 2 * guess))[0];
    if (best && best[1] - best[0] < (b - a) * 0.85) middles.push((best[0] + best[1]) / 2);
  }
  if (middles.length < 5) return guess;
  const x = middles.sort((a, b) => a - b)[middles.length >> 1], limit = (t1 - t0) * 0.16;
  return Math.min(guess + limit, Math.max(guess - limit, x));
}

function snap(rule, s, x, y, view) {
  const front = (view.facing ?? 1) > 0;
  const nearest = (runs, v) => runs.sort((p, q) => Math.max(p[0] - v, v - p[1]) - Math.max(q[0] - v, v - q[1]))[0];
  if (rule === 'arm') {
    const [x0, , x1] = s.box;
    x = Math.min(x1 - 2, Math.max(x0 + 1, x));
    const r = nearest(s.column(x), y);
    return r ? [x, (r[0] + r[1]) / 2] : [x, y];
  }
  const e = rule && s.extent(y);
  if (!e) return [x, y];
  if (rule === 'inside') return [Math.min(e[1], Math.max(e[0], x)), y];
  if (rule === 'edge') return [x < view.zero ? e[0] : e[1], y];
  if (rule === 'limb') { const r = nearest(s.row(y), x); return [(r[0] + r[1]) / 2, y]; }
  if (rule === 'centre') return [(e[0] + e[1]) / 2, y];
  return [(rule === 'front') === front ? e[1] : e[0], y];
}
