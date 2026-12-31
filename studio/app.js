// Base Mesh Studio's window: pictures in, model out. The work itself is done by studio.py.
import { measure } from '/mark/measure.js';
import { fitStyle, hanging, newShoulders } from '/mark/fit.js';
import { Viewer } from '/ui/viewer.js';
import { glb, obj } from '/ui/exporter.js';

const $ = (id) => document.getElementById(id), all = (q) => [...document.querySelectorAll(q)];
const STEP = { picture: ['อ่านรูป', 1], facet: ['ปั้นทั้งตัว', 3], skull: ['ปั้นกะโหลก (SDF)', 22], head: ['ปั้นหน้า จมูก หู', 42], body: ['ปั้นตัว แขน ขา มือ', 3],
  assemble: ['ลดเหลี่ยมและต่อเป็นผิวเดียว', 32], hair: ['ใส่ผม', 3], facet_hair: ['ใส่ผมเหลี่ยม', 1],
  hair_trace: ['ปั้นผมจากรูป', 25], facet_wear: ['ใส่ชุด', 1], wear_trace: ['ปั้นชุดจากรูป', 25] };
const RINGS = { low: { torso: 6, leg: 6, arm: 2 }, normal: null, high: { torso: 11, leg: 11, arm: 5 } };
const TIP = {
  picture: 'เปิดไฟล์รูปไม่ได้ ลองบันทึกใหม่เป็น PNG หรือ JPG',
  skull: 'อ่านเส้นขอบหัวไม่ได้ ตรวจจุดยอดหัว คาง หู และดูว่าพื้นหลังเป็นสีเรียบ',
  head: 'ปั้นหน้าไม่ได้ ตรวจจุดตา จมูก ปาก และหู ทั้งสองภาพ',
  facet: 'ปั้นตัวไม่ได้ ตรวจจุดทั้งตัว โดยเฉพาะไหล่ ศอก ข้อมือ ปลายนิ้ว และดูว่าแขนไม่แตะลำตัว',
  body: 'ปั้นตัวไม่ได้ ตรวจจุดไหล่ รักแร้ ข้อมือ เอว เป้า เข่า ข้อเท้า และดูว่าแขนกางตรง',
  assemble: 'ต่อหัวกับตัวไม่ได้ ตรวจจุดคอ คาง และหู', hair: 'ใส่ผมไม่ได้ โมเดลตัวเปล่ายังใช้ได้',
  facet_hair: 'ใส่ผมไม่ได้ โมเดลตัวเปล่ายังใช้ได้', hair_trace: 'ปั้นผมจากรูปนี้ไม่ได้ โมเดลตัวเปล่ายังใช้ได้',
  facet_wear: 'ใส่ชุดไม่ได้ โมเดลที่ยังไม่ใส่ชุดใช้ได้', wear_trace: 'ปั้นชุดจากรูปนี้ไม่ได้ โมเดลที่ยังไม่ใส่ชุดใช้ได้',
};

let info = { characters: [], styles: {}, points: [] }, current = null, hair = '', project = null;     // hair: the hairstyle or the outfit that is shown
let mode = 'auto', source = 'sheet', files = {}, heightTouched = false, busy = false;
const viewer = new Viewer($('view'), $('gizmo'));

async function api(path, body) {
  const raw = body instanceof Blob;
  const r = await fetch(`/api/${path}`, body === undefined ? {} : { method: 'POST', headers: { 'X-Sculpt': '1' }, body: raw ? body : JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error ?? `HTTP ${r.status}`);
  return data;
}

let toastTimer;
function toast(text) {
  $('toast').textContent = text; $('toast').classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').classList.remove('show'), 4500);
}

function make(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}

function ask(text, yes) {
  $('askText').textContent = text; $('askYes').textContent = yes;
  return new Promise((done) => {
    const end = (v) => { $('ask').close(); done(v); };
    $('askYes').onclick = () => end(true); $('askNo').onclick = () => end(false); $('ask').oncancel = () => done(false);
    $('ask').showModal();
  });
}

const choose = (list, on) => list.forEach((b) => b.classList.toggle('on', b === on));

// ---------------------------------------------------------------- lists and panels

async function reload() {
  info = await api('studio');
  if (current) current = info.characters.find((c) => c.id === current.id) ?? null;
  const list = $('style'), kept = list.value;         // the point editor may have saved a new one
  list.replaceChildren(new Option('Auto', 'auto'), ...Object.entries(info.styles).map(([k, s]) => new Option(s.bodied ? s.title : `${s.title} · หัวโล้นเท่านั้น`, k)));
  list.value = kept in info.styles ? kept : 'auto';
}

function drawAssets() {
  const add = make('button', 'asset new');
  add.innerHTML = '<i><svg><use href="#i-plus"/></svg></i>';
  add.append('New Character');
  add.onclick = () => select(null);
  $('assets').replaceChildren(add, ...info.characters.map((c) => {
    const b = make('button', `asset${c.id === current?.id ? ' on' : ''}`), img = make('img');
    img.alt = ''; img.loading = 'lazy';
    img.src = c.thumb ? `/thumb/${c.id}?v=${c.thumb}` : `/image/${c.id}/${encodeURIComponent(c.data.views.front.image)}`;
    b.append(img, make('span', '', c.data.title));
    if (!c.built) b.append(make('em', '', 'ยังไม่สร้าง'));
    else if (c.changed > c.built + 1) b.append(make('em', '', 'จุดเปลี่ยน'));
    b.title = c.id; b.onclick = () => select(c.id);
    return b;
  }));
}

function lines(rows) {
  return rows.map(([a, b]) => { const r = make('div', 'rowline'); r.append(make('span', '', a), make('span', '', b)); return r; });
}

function drawProperty() {
  const page = $('property');
  if (!current) return page.replaceChildren(make('p', '', 'เลือกตัวละครจาก Assets ก่อน'));
  const { data, report: r } = current;
  const remove = make('button', 'wide danger', 'ย้ายไปถังขยะ');
  remove.onclick = async () => {
    if (!await ask(`ย้าย “${data.title}” ไปถังขยะ? (ยังอยู่ในโฟลเดอร์ trash เอากลับได้)`, 'ย้าย')) return;
    try { await api(`remove/${current.id}`, {}); await select(null, true); toast('ย้ายไปโฟลเดอร์ trash แล้ว'); } catch (e) { toast(e.message); }
  };
  const count = project ? project.objects.reduce((n, o) => n + o.mesh.faces.reduce((m, f) => m + f.length - 2, 0), 0) : 0;
  page.replaceChildren(make('h2', '', data.title), ...lines([
    ['File', current.id], ['Style', info.styles[data.style]?.title ?? '–'], ['Height', `${data.height} m`],
    ...(project ? [['Triangles', count.toLocaleString()], ['Objects', project.objects.length], ['Joints', project.objects[0].skin.cuts.length]] : []),
    ...(r ? [['Detail in picture', `${r.pixel_mm} mm / px`]] : [])]), make('br'), remove);
}

function drawReport() {
  const r = current?.report, box = $('report');
  if (!r) return box.replaceChildren(make('p', '', 'ยังไม่มีโมเดล'));
  const say = (good, text) => make('div', `issue ${good ? 'good' : ''}`, text);
  const px = Object.values(r.outline_px), mean = px.reduce((a, b) => a + b, 0) / px.length, { dressed, unread } = current.data;
  box.replaceChildren(
    say(r.closed, r.closed ? 'ผิวปิดชิ้นเดียว ไม่มีรู' : 'ผิวยังไม่ปิด'),
    say(!r.crossings.length, r.crossings.length ? `ผิวทะลุกัน ${r.crossings.length} จุด (จุดแดงบนโมเดล)` : 'ไม่มีผิวทะลุกัน'),
    say(!r.inward, r.inward ? `มีหน้าพับเข้าด้านใน ${r.inward} หน้า มักอยู่ที่หู ใช้งานได้แต่ควรดู` : 'ไม่มีหน้าพับกลับ'),
    ...(dressed ? [say(true, 'รูปมีผมและชุด: หน้าวัดจากรูป ตัวข้างใต้คำนวณจากส่วนที่เห็น')] : px.length ? [say(mean < 1.5, `หัวต่างจากเส้นในรูปเฉลี่ย ${mean.toFixed(2)} px`)] : []),
    ...(unread ? [say(false, `ปั้นตามเส้นขอบของรูป ผมและชุดจึงติดมาเป็นตัว ถ้ารูปใส่อยู่ (อ่านตัวข้างใต้ไม่ได้: ${unread})`)] : []),
    ...lines([['Body triangles', r.tris.toLocaleString()], ['Points', r.points.toLocaleString()], ['Left/right difference', `${r.mirror_mm} mm`]]));
}

/** How much of the picture's hair, or of its dressed figure, a model covers, side by side. */
function covering(what, over) {
  const view = { front: 'หน้า', side: 'ข้าง', back: 'หลัง' };
  return lines([...Object.entries(over).map(([v, n]) => [`${what} ด้าน${view[v]}`, `${Math.round(n * 100)}%`]),
    ...(current.data.views.back?.image && !over.back ? [['ภาพด้านหลัง', 'ไม่ได้ใช้: ท่าไม่ตรงกับด้านหน้า']] : [])]);
}

function drawHair() {
  const worn = (w) => current?.worn.includes(w), traced = (h) => current?.traced.includes(h) || worn(h), list = [['', 'ไม่มีผม (ตัวเปล่า)'], ...(current?.hair ?? []).map((h) => [h, traced(h) ? 'ผมจากรูป' : h])];
  const outfits = Object.entries(current?.outfits ?? {});
  $('wearTitle').hidden = !outfits.length;
  const choices = (entries) => entries.map(([h, text]) => {
    const b = make('button', `choice${h === hair ? ' on' : ''}`, text);
    if (h && !current.models.includes(h)) b.append(make('small', '', ' · จะใส่ตอนกด Generate'));
    else if (current?.stale.includes(h)) b.append(make('small', '', traced(h) ? ' · จุดใหม่กว่าโมเดล' : ' · เส้นใหม่กว่าโมเดล'));
    b.onclick = async () => { hair = h; await showModel(); drawAll(); };
    return b;
  });
  $('hairList').replaceChildren(...choices(list));
  const called = (w, h) => worn(w) ? h ? 'ผมและชุดจากรูป' : 'ชุดจากรูป' : h ? `${w} + ผม ${h}` : w;
  $('wearList').replaceChildren(...choices(outfits.map(([w, h]) => [w, called(w, h)])), ...(current?.covered && current.models.some(worn) ? covering('ทับกับตัวในรูป', current.covered) : []), ...outfits.map(([w]) => {
    const again = make('button', 'wide', worn(w) ? 'ปั้นชุดใหม่จากรูป' : `ใส่ชุดใหม่: ${w}`);
    again.disabled = busy;
    again.onclick = () => buildHair(w);
    return again;
  }));
}

function drawHairMarks() {
  $('hairHelp').hidden = !!current?.hair.length && current.hair.every((h) => current.laid.includes(h) || current.traced.includes(h));
  $('hairMarks').replaceChildren(...(current?.hair.length ? current.hair.flatMap((h) => {
    if (current.traced.includes(h)) {       // made from the character's own pictures: no lines either
      const again = make('button', 'wide', 'ปั้นผมใหม่จากรูป');
      again.onclick = () => buildHair(h);
      return [make('p', '', 'ผมจากรูป: โปรแกรมปั้นเองตามภาพทุกด้านที่มี ไม่มีเส้นให้แก้'), ...(current.overlap && current.models.includes(h)
        ? covering('ทับกับผมในรูป', current.overlap) : []), again];
    }
    if (current.laid.includes(h)) {         // facets laid by hand: no lines to change
      const again = make('button', 'wide', `ใส่ผมใหม่: ${h}`);
      again.onclick = () => buildHair(h);
      return [make('p', '', `${h}: ผมเหลี่ยมที่วางไว้ทีละชิ้น ไม่มีเส้นให้แก้`), again];
    }
    const edit = make('button', 'wide', `แก้เส้นผม: ${h}`), sculpt = make('button', 'wide', `ปั้นผมใหม่ตามเส้น: ${h}`);
    edit.onclick = () => openEditor(h);
    sculpt.onclick = () => buildHair(h);
    return [edit, sculpt];
  }) : [make('p', '', current ? 'ตัวละครนี้ยังไม่มีเส้นผม' : 'เลือกตัวละครก่อน')]));
}

function drawJoints() {
  const cuts = project?.objects[0].skin?.cuts ?? [];
  $('jointList').replaceChildren(...(cuts.length ? lines(cuts.map((c) => [c.joint, `${c.parent} → ${c.name}`])) : [make('p', '', 'ยังไม่มีโมเดล')]));
}

async function drawChecks() {
  const box = $('pointCheck');
  $('editPoints').disabled = !current;
  if (!current) return box.replaceChildren(make('p', '', 'เลือกตัวละครก่อน'));
  const { check } = await api('check', current.data);
  box.replaceChildren(...(check.length ? check.map((q) => make('div', `issue ${q.level}`, q.text)) : [make('div', 'issue good', 'ครบ 34 จุด ไม่พบปัญหา')]));
}

function drawGenerate() {
  const c = current;
  $('title').textContent = c ? c.data.title : '';
  $('style').disabled = !!c && !c.data.dressed;          // under hair and clothes any style's body can be put
  detailApplies();
  $('slotHint').hidden = !!c;
  all('#source button').forEach((b) => { b.disabled = !!c; });
  if (c) source = c.data.views.front.image === c.data.views.side.image ? 'sheet' : 'split';
  choose(all('#source button'), $('source').querySelector(`[data-source=${source}]`));
  for (const slot of all('.slot')) {
    const v = slot.dataset.slot, input = slot.querySelector('input'), file = c?.data.views[v]?.image;
    slot.hidden = v !== 'front' && source === 'sheet' || !!c && !file;
    input.disabled = !!c;
    slot.querySelector('b').textContent = v === 'back' ? 'Back' : v === 'side' ? 'Side' : source !== 'sheet' ? 'Front' : c && !c.data.views.back ? 'Front + Side' : 'Front + Side + Back';
    slot.querySelector('img')?.remove();
    const src = c ? file && `/image/${c.id}/${encodeURIComponent(file)}` : files[v]?.url;
    if (src) { const img = make('img'); img.src = src; img.alt = ''; slot.append(img); }
  }
  $('generate').disabled = busy || !c && (!files.front || source === 'split' && !files.side);
  $('generate').textContent = c?.built ? 'Generate Again' : 'Generate';
  $('editPoints').disabled = !c;
  all('[data-export]').forEach((b) => { b.disabled = !project; });
  all('[data-space=points]').forEach((b) => { b.disabled = !c || busy; });
  $('empty').hidden = !!project || busy || !$('failed').hidden;
  $('empty').querySelector('p').textContent = c ? 'ตัวละครนี้ยังไม่ได้สร้าง กด Generate' : 'ใส่รูปด้านหน้า ด้านข้าง และด้านหลัง แล้วกด Generate';
}

function drawAll() { drawAssets(); drawProperty(); drawReport(); drawHair(); drawHairMarks(); drawJoints(); drawGenerate(); }

async function showModel() {
  project = null;
  if (current?.built) project = await (await fetch(`/api/model/${current.id}${hair && current.models.includes(hair) ? `/${hair}` : ''}`)).json();
  await viewer.show(project, current?.report);
}

let turn = 0;
async function select(id, fresh) {
  const mine = ++turn;
  if (fresh) await reload();
  current = id ? info.characters.find((c) => c.id === id) : null;
  hair = Object.keys(current?.outfits ?? {}).findLast((w) => current.models.includes(w)) ?? (current?.models.at(-1) || current?.worn[0] || current?.traced[0] || '');
  $('failed').hidden = true;
  if (current) {
    $('name').value = current.data.title; $('height').value = current.data.height; $('style').value = current.data.style ?? 'auto';
    const rings = JSON.stringify(current.body.rings ?? null);
    $('detail').value = Object.keys(RINGS).find((k) => JSON.stringify(RINGS[k]) === rings) ?? 'custom';
    $('palm').value = current.body.hand_width ?? 0.5;
  } else {
    files = {}; heightTouched = false;
    $('name').value = ''; $('style').value = 'auto'; $('height').value = '1.60'; $('detail').value = 'normal'; $('palm').value = 0.5;
  }
  $('palmOut').textContent = (+$('palm').value).toFixed(2);
  await showModel();
  if (mine !== turn) return;
  drawAll();
  drawChecks().catch((e) => toast(e.message));
  if (current?.built && !current.thumb) await thumbnail();
}

async function thumbnail() {
  const c = current;
  await api(`thumb/${c.id}`, await viewer.picture(320, 20));
  c.thumb = Date.now();
  drawAssets();
}

// ---------------------------------------------------------------- a new character

/** A body that is moved onto the marks (facet.py) has one level of detail. */
function detailApplies() { $('detail').disabled = !!current?.data.dressed || info.styles[$('style').value]?.build === 'facet'; }

const TALLEST = 1024;       // a larger picture shows nothing more to sculpt, but takes minutes to read

/** A picture file, on a plain background if it was transparent, and no taller than TALLEST. */
async function readPicture(file) {
  const url = URL.createObjectURL(file), img = new Image();
  img.src = url;
  try { await img.decode(); } catch { throw new Error('เปิดรูปนี้ไม่ได้ ใช้ไฟล์ PNG, JPG หรือ WebP'); }
  if (img.naturalHeight < 300) throw new Error('รูปเล็กเกินไป ควรสูงอย่างน้อย 700 px');         // a side view may be narrow
  const k = Math.min(1, TALLEST / img.naturalHeight);
  const c = Object.assign(document.createElement('canvas'), { width: Math.round(k * img.naturalWidth), height: Math.round(k * img.naturalHeight) }), g = c.getContext('2d');
  g.imageSmoothingQuality = 'high';
  g.drawImage(img, 0, 0, c.width, c.height);
  const opaque = [[0, 0], [c.width - 1, 0], [0, c.height - 1], [c.width - 1, c.height - 1]].every(([x, y]) => g.getImageData(x, y, 1, 1).data[3] > 250);
  if (opaque && k === 1) return { blob: file, url, img };
  if (!opaque) { g.fillStyle = '#3f9ee8'; g.fillRect(0, 0, c.width, c.height); g.drawImage(img, 0, 0, c.width, c.height); }
  const blob = await new Promise((r) => c.toBlob(r, 'image/png')), flat = new Image(), next = URL.createObjectURL(blob);
  flat.src = next; await flat.decode(); URL.revokeObjectURL(url);
  return { blob, url: next, img: flat };
}

/** The sculpted style whose head is nearest in size to the drawn one. */
function nearestStyle(facts) {
  const share = (m) => (m.neck - m.crown) / (m.sole - m.crown);
  return Object.keys(info.styles).filter((k) => info.styles[k].build !== 'facet' && info.styles[k].auto !== false).sort((a, b) => Math.abs(share(info.styles[a].views.front.measure) - share(facts)) - Math.abs(share(info.styles[b].views.front.measure) - share(facts)))[0];
}

/** Whether the top of the head has another colour than the face: hair or a hat. The outline does not tell where
 *  the head is under it, so no points can be placed by it. */
function capped(img, { crown, neck, sole, zero, box: [x0, , x1] }) {
  if (neck - crown < 0.08 * (sole - crown)) return true;           // that is no neck
  const high = neck - crown, wide = Math.max(4, Math.min(0.3 * high, 0.2 * (x1 - x0)));
  const c = Object.assign(document.createElement('canvas'), { width: img.naturalWidth, height: img.naturalHeight }), g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  const colour = (from, to) => {
    const d = g.getImageData(zero - wide / 2, crown + from * high, wide, Math.max(1, (to - from) * high)).data;
    return [0, 1, 2].map((i) => d.filter((_, k) => k % 4 === i).sort()[d.length >> 3]);
  };
  const face = colour(0.6, 0.85);
  return [[0.05, 0.12], [0.12, 0.2], [0.2, 0.3]].some((q) => Math.hypot(...colour(...q).map((v, i) => v - face[i])) > 54);
}

/** Style, views and points of a figure from its outline: bare, or as good as. `where`: the views' columns, if known. */
function outlined(front, side, where) {
  const shapes = measure({ front: front.img, side: side.img }, where);
  if (!shapes.front) throw new Error('หาตัวละครในรูปไม่เจอ: พื้นหลังต้องเป็นสีเรียบ และต่างจากสีผิว');
  if (!shapes.side) throw new Error(source === 'sheet' ? 'เจอแค่ตัวเดียวในรูป: ต้องมีทั้งด้านหน้าและด้านข้าง เว้นช่องว่างระหว่างกัน หรือเลือกแบบแยกสองรูป' : 'หาตัวละครในรูปด้านข้างไม่เจอ');
  const f = shapes.front.facts, s = shapes.side.facts, [x0, y0, x1, y1] = f.box;
  const arm = (t) => { const [r] = shapes.front.column(x0 + (x1 - x0) * t); return r ? (r[0] + r[1]) / 2 : 0; };
  const level = x1 - x0 >= 0.55 * (y1 - y0) && Math.abs(arm(0.04) - arm(0.2)) <= 0.35 * 0.16 * (x1 - x0), hangs = hanging(shapes.front);
  if (!level && !hangs) throw new Error('แขนแนบลำตัวหรือไม่เห็นเต็มแขน: ต้องกางแขนตรง (T-pose) หรือกางเฉียงลงให้เห็นช่องระหว่างแขนกับตัว (A-pose)');
  // Hanging arms can only be read by the faceted builder
  const faceted = Object.keys(info.styles).find((k) => info.styles[k].build === 'facet');
  const style = $('style').value !== 'auto' ? $('style').value : level ? nearestStyle(f) : faceted;
  if (!level && info.styles[style]?.build !== 'facet') throw new Error(`แขนในรูปเฉียงลง (A-pose): ใช้ได้กับสไตล์ ${info.styles[faceted]?.title ?? 'เหลี่ยม'} เท่านั้น สไตล์อื่นต้องกางแขนตรง (T-pose)`);
  const views = { front: { zero: f.zero, measure: f }, side: { zero: s.zero, facing: s.facing, measure: s } };
  return { style, views, points: fitStyle(info.styles[style], { views }, shapes, info.points), level };
}

/** The program looks for a face, and works out the body under hair and clothes. A bare figure has
 *  only `views`; `unread`: why it could not. */
async function readDressed(wanted, front, side) {
  $('progressTitle').textContent = 'กำลังอ่านรูป…'; $('progressBar').style.width = '0'; $('progressSteps').replaceChildren();
  $('stop').hidden = true; $('progress').hidden = false;
  try { return await api(`read/${wanted}/${front.size}`, new Blob(side ? [front, side] : [front])); } finally { $('progress').hidden = true; $('stop').hidden = false; }
}

async function create() {
  const front = files.front, side = source === 'split' ? files.side : front, split = side !== front;
  let found = null, why = null;
  try { found = outlined(front, side); } catch (e) { why = e; }
  const seen = await readDressed($('style').value, front.blob, split && side.blob);
  if (seen.points) found = seen;
  else if (seen.bodiless) throw new Error(seen.unread);
  else {
    // The program tells the views apart by what they show, the outline alone by their width
    if (seen.views) try { found = outlined(front, side, seen.views); } catch (e) { why ??= e; }
    if (seen.unread && found && capped(front.img, found.views.front.measure)) throw new Error(`${seen.unread} · รูปมีผมหรือหมวก จึงวางจุดจากเส้นขอบแทนไม่ได้`);
    if (seen.unread && found) found.unread = seen.unread;       // told in the report
    else if (seen.unread) why = new Error(seen.unread);
  }
  if (!found) throw why;
  const title = $('name').value.trim() || 'My character';
  const base = title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 32) || 'character';
  let id = base;
  for (let n = 2; info.characters.some((c) => c.id === id); n++) id = `${base}_${n}`;
  const { style, dressed, unread, views, points } = found;
  views.front.image = (await api(`image/${id}/${split ? 'front' : 'image'}`, front.blob)).file;
  views.side.image = split ? (await api(`image/${id}/side`, side.blob)).file : views.front.image;
  if (split && files.back) views.back = { image: (await api(`image/${id}/back`, files.back.blob)).file };
  await api(`character/${id}`, { format: 'sculpt-character', version: 1, title, style, height: heightTouched ? +$('height').value : info.styles[style].height,
    ...(dressed ? { dressed } : {}), ...(unread ? { unread } : {}), views, points });
  return id;
}

/** Characters made before the program could see what the pictures show: hair and clothes, if they could
 *  not be built, else the shoulders, unless edited by hand (the points still lie where the program had put them). */
async function renew(id) {
  await reload();
  const c = structuredClone(current.data), images = {};
  const same = (a, b) => typeof a === 'number' ? Math.abs(a - b) < 0.6 : !!a && !!b && Object.keys(b).every((k) => same(a[k], b[k]));
  if (c.dressed) {          // level arms: the shoulders are measured since; an open mouth is seen since
    const [front, side] = await Promise.all(['front', 'side'].map(async (v) => (await fetch(`/image/${id}/${encodeURIComponent(c.views[v].image)}`)).blob()));
    const seen = await readDressed(c.style, front, c.views.side.image !== c.views.front.image && side);
    if (seen.was?.some((w) => same(c.points, w))) await api(`character/${id}`, { ...c, points: seen.points });
    return;
  }
  if (!current.built && c.style) {
    const [front, side] = await Promise.all(['front', 'side'].map(async (v) => (await fetch(`/image/${id}/${encodeURIComponent(c.views[v].image)}`)).blob()));
    const seen = await readDressed(c.style, front, c.views.side.image !== c.views.front.image && side);
    if (seen.points) {
      for (const v of ['front', 'side']) c.views[v] = { ...seen.views[v], image: c.views[v].image };
      delete c.unread;
      return api(`character/${id}`, { ...c, dressed: true, points: seen.points });
    }
  }
  if (!info.styles[c.style] || info.styles[c.style].build === 'facet') return;
  for (const v of ['front', 'side']) { images[v] = new Image(); images[v].src = `/image/${id}/${c.views[v].image}`; await images[v].decode(); }
  const shapes = measure(images, c.views), points = shapes.front && shapes.side && newShoulders(info.styles[c.style], c, shapes, info.points);
  if (points) await api(`character/${id}`, { ...c, points });
}

/** The body of another style under the same hair and clothes: the pictures are read again for it. */
async function restyle(style) {
  const { id, data } = current, c = structuredClone(data);
  const [front, side] = await Promise.all(['front', 'side'].map(async (v) => (await fetch(`/image/${id}/${encodeURIComponent(c.views[v].image)}`)).blob()));
  const seen = await readDressed(style, front, c.views.side.image !== c.views.front.image && side);
  if (!seen.points) throw new Error(seen.unread ?? 'อ่านรูปนี้เป็นสไตล์อื่นไม่ได้');
  for (const v of ['front', 'side']) c.views[v] = { ...seen.views[v], image: c.views[v].image };
  await api(`character/${id}`, { ...c, style: seen.style, points: seen.points });
  await reload();
}

async function generate() {
  const height = +$('height').value;
  if (!(height >= 0.1 && height <= 10)) return toast('ความสูงต้องอยู่ระหว่าง 0.1–10 เมตร');
  busy = true; drawGenerate();
  let made = null;
  try {
    if (!current) made = await create();
    const id = made ?? current.id, wanted = hair, before = current?.data.dressed;
    const style = $('style').value;
    if (!made && current.data.dressed && style !== current.data.style) await restyle(style);
    if (!made && ($('name').value.trim() !== current.data.title || height !== current.data.height)) {
      await api(`character/${id}`, { ...current.data, title: $('name').value.trim() || current.data.title, height });
    }
    if (!made) await renew(id);
    const palm = +$('palm').value;
    const detail = $('detail').value;
    await api(`settings/${id}`, { ...(detail === 'custom' ? {} : { rings: RINGS[detail] }), hand_width: palm === 0.5 ? null : palm });
    busy = false;
    await select(id, true);
    hair = wanted || !before && (current.worn[0] || current.traced[0]) || ''; drawHair();         // new, or only now read with its hair on
    if (made && mode === 'manual') { openEditor(); return toast('วางจุดให้แล้ว ตรวจแล้วกด Save & Generate'); }
    const { check } = await api('check', current.data), bad = check.filter((q) => ['missing', 'error'].includes(q.level));
    if (bad.length) { openEditor(); return toast(`ต้องแก้จุดก่อน: ${bad[0].text}`); }
    await api(`build/${id}`, { hair });
    follow();
  } catch (e) { busy = false; drawGenerate(); toast(e.message); }
}

/** Only the hair, or an outfit with its hair, on the body as it is. */
async function buildHair(style) {
  if (!current || busy) return;
  hair = style; busy = true; drawAll();
  try { await api(`build/${current.id}`, { hair, hairOnly: true }); follow(); } catch (e) { busy = false; drawGenerate(); toast(e.message); }
}

// ---------------------------------------------------------------- progress

let following = false;
async function follow() {
  if (following) return;
  following = busy = true;
  $('failed').hidden = true; $('progress').hidden = false; drawGenerate();
  let job = null, shown = 0, since = Date.now(), last = '', lost = 0;
  const seconds = (s) => s === 'facet' && current?.data.dressed ? 12 : STEP[s]?.[1] ?? 0;        // with a face to draw
  while (true) {
    try { job = await api('job'); lost = 0; } catch (e) { if (++lost > 5) { toast(`ติดต่อโปรแกรมไม่ได้: ${e.message}`); break; } }
    if (job && job.state !== 'running') break;
    if (job) {
      if (job.step !== last) { last = job.step; since = Date.now(); }
      const total = job.steps.reduce((n, s) => n + seconds(s), 0), done = job.done.reduce((n, s) => n + seconds(s), 0);
      const own = seconds(job.step), part = own * (1 - Math.exp(-(Date.now() - since) / 1000 / own * 1.6));
      shown = Math.max(shown, (done + part) / total);
      $('progressBar').style.width = `${shown * 100}%`;
      $('progressTitle').textContent = `กำลังสร้าง… ${Math.round(shown * 100)}% · ${Math.round(job.seconds)} วินาที`;
      $('progressSteps').replaceChildren(...job.steps.map((s) => make('li', job.done.includes(s) ? 'done' : s === job.step ? 'now' : '', STEP[s][0])));
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  following = busy = false;
  $('progress').hidden = true;
  if (!job || job.state === 'none') return drawGenerate();
  const wanted = hair;
  await select(job.id, true);
  if (current?.models.includes(wanted)) { hair = wanted; await showModel(); drawAll(); }
  if (job.state === 'done') {
    toast(job.bald && !current?.models.some((m) => current.worn.includes(m)) ? `เสร็จใน ${Math.round(job.seconds)} วินาที ในรูปไม่มีผม จึงได้ตัวเปล่า`
      : job.bare ? `เสร็จใน ${Math.round(job.seconds)} วินาที ในรูปไม่มีชุด` : job.warnings.length || current?.data.unread ? `เสร็จใน ${Math.round(job.seconds)} วินาที มีจุดที่ควรดูในหน้า Mesh` : `เสร็จใน ${Math.round(job.seconds)} วินาที`);
  } else if (job.state === 'failed') {
    $('failText').textContent = current?.data.unread ? `อ่านตัวใต้ผมและชุดไม่ได้: ${current.data.unread} จึงปั้นตามเส้นขอบ ซึ่งใช้ได้เฉพาะตัวหัวโล้น ชุดรัดรูป`
      : /stray point/.test(job.error) ? 'เส้นขอบหัวหรือคอมีของบัง (ผม ชุด เครื่องประดับ) หรือจุดรอบหัววางไม่ตรง ตรวจจุดยอดหัว คาง และหู' : TIP[job.step] ?? 'เกิดข้อผิดพลาด';
    $('failDetail').textContent = `${job.error}\n\n${job.detail}`.trim();
    $('failed').hidden = false;
  } else toast('ยกเลิกแล้ว');
  drawGenerate();
}

// ---------------------------------------------------------------- the point editor

let editing = '';     // the hairstyle whose lines are open
/** The points of the body, or the lines of a hairstyle. */
async function openEditor(style) {
  if (!current || busy || !await closeEditor()) return;
  editing = typeof style === 'string' ? style : '';
  $('editor').src = editing ? `/mark/hair.html?embed=${current.id}&style=${editing}` : `/mark/index.html?embed=${current.id}`;
  $('editor').hidden = $('editbar').hidden = false;
  document.body.classList.add('editing');
  choose(all('[data-space]'), editing ? null : document.querySelector('[data-space=points]'));
}

/** The editor saves first; it answers with a message. */
function saveEditor() {
  return new Promise((done) => {
    const answer = (e) => {
      if (e.origin !== location.origin || e.source !== $('editor').contentWindow || !e.data?.sculpt) return;
      removeEventListener('message', answer);
      done(e.data.sculpt === 'saved');
    };
    addEventListener('message', answer);
    $('editor').contentWindow.postMessage({ sculpt: 'save' }, location.origin);
  });
}

async function closeEditor() {
  if ($('editor').hidden) return true;
  if (!await saveEditor()) return false;
  $('editor').hidden = $('editbar').hidden = true;
  document.body.classList.remove('editing');
  $('editor').src = 'about:blank';
  choose(all('[data-space]'), document.querySelector('[data-space=model]'));
  await select(current.id, true);
  return true;
}

// ---------------------------------------------------------------- export

async function save(kind) {
  const name = hair && current.models.includes(hair) ? `${current.id}_${hair}` : current.id;
  try {
    const list = kind === 'lowpoly' ? [[`${name}.lowpoly.json`, new Blob([JSON.stringify(project)])]]
      : kind === 'glb' ? [[`${name}.glb`, await glb(project)]]
        : kind === 'obj' ? await obj(project, name) : [[`${name}.png`, await viewer.picture(1600)]];
    const saved = [];
    for (const [n, blob] of list) saved.push((await api(`export/${current.id}/${n}`, blob)).file);
    $('exported').textContent = `บันทึกแล้ว: ${saved[0]}`;
    toast(`บันทึกแล้ว ${list.map(([n]) => n).join(', ')}`);
  } catch (e) { toast(`บันทึกไม่ได้: ${e.message}`); }
}

// ---------------------------------------------------------------- buttons

for (const b of all('[data-panel]')) b.onclick = () => {
  choose(all('[data-panel]'), b);
  all('[data-page]').forEach((p) => { p.hidden = p.dataset.page !== b.dataset.panel; });
  viewer.set({ joints: b.dataset.panel === 'joints', faults: b.dataset.panel === 'check' });
};
for (const b of all('#mode button')) b.onclick = () => { mode = b.dataset.mode; choose(all('#mode button'), b); };
for (const b of all('#source button')) b.onclick = () => { source = b.dataset.source; drawGenerate(); };
for (const b of all('#look button')) b.onclick = () => { choose(all('#look button'), b); viewer.set({ look: b.dataset.look }); };
for (const b of all('[data-side]')) b.onclick = () => { choose(all('[data-side]'), b); all('[data-tab]').forEach((p) => { p.hidden = p.dataset.tab !== b.dataset.side; }); };
for (const b of all('[data-view]')) b.onclick = () => viewer.turn(+b.dataset.view);
for (const b of all('[data-export]')) b.onclick = () => save(b.dataset.export);
for (const slot of all('.slot')) {
  const take = async (file) => {
    if (!file || current) return;
    try { files[slot.dataset.slot] = await readPicture(file); if (!$('name').value) $('name').value = file.name.replace(/\.[^.]+$/, '').slice(0, 40); } catch (e) { toast(e.message); }
    drawGenerate();
  };
  const input = slot.querySelector('input');
  input.onchange = () => { take(input.files[0]); input.value = ''; };
  slot.ondragover = (e) => { e.preventDefault(); slot.classList.add('over'); };
  slot.ondragleave = () => slot.classList.remove('over');
  slot.ondrop = (e) => { e.preventDefault(); slot.classList.remove('over'); take(e.dataTransfer.files[0]); };
}
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => e.preventDefault());
$('wire').onchange = () => viewer.set({ wire: $('wire').checked });
$('face').onchange = () => viewer.set({ face: $('face').checked });
$('light').onclick = () => viewer.light();
$('spin').onclick = () => { viewer.controls.autoRotate = !viewer.controls.autoRotate; $('spin').classList.toggle('on', viewer.controls.autoRotate); };
$('grid').onclick = () => { viewer.floor.visible = !viewer.floor.visible; $('grid').classList.toggle('on', viewer.floor.visible); };
$('home').onclick = () => viewer.turn(20);
$('palm').oninput = () => { $('palmOut').textContent = (+$('palm').value).toFixed(2); };
$('height').oninput = () => { heightTouched = true; };
$('style').onchange = () => { detailApplies(); const s = info.styles[$('style').value]; if (s && !heightTouched) $('height').value = s.height.toFixed(2); };
$('generate').onclick = generate;
$('stop').onclick = () => api('stop', {});
$('editPoints').onclick = $('failPoints').onclick = () => { $('failed').hidden = true; openEditor(); };
$('failClose').onclick = () => { $('failed').hidden = true; drawGenerate(); };
$('closeEditor').onclick = document.querySelector('[data-space=model]').onclick = closeEditor;
document.querySelector('[data-space=points]').onclick = openEditor;
$('saveBuild').onclick = async () => {
  const style = editing;
  if (!await closeEditor()) return;
  if (style) buildHair(style); else generate();
};
$('openFolder').onclick = async () => {
  if (!current) return toast('เลือกตัวละครก่อน');
  if (!(await api(`reveal/${current.id}`, {})).ok) toast('ยังไม่เคย Export ตัวนี้');
};
addEventListener('keydown', (e) => { if (e.code === 'KeyF' && !e.ctrlKey && !e.target.closest('input,select,dialog')) viewer.turn(20); });

await reload();
await select(info.job?.state === 'running' ? info.job.id : info.characters.find((c) => c.built)?.id ?? null);
if (info.job?.state === 'running') follow();
window.__studio = { viewer, get project() { return project; } };
