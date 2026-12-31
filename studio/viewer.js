// The 3D view: builds meshes from a LowPoly Studio project and shows them.
import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';

const LENS = 28;        // degrees from top to bottom
const LIGHTS = [
  // As the pictures have it: a soft sky with shadows, and a lamp above that goes round with the eye (across, up, towards it)
  { sky: 0xffffff, ground: 0x9a938c, ambient: 1.3, key: 1.7, at: [0.2, 0.65, 0.85], follows: true, dome: 0.9, even: 0.66 },
  { sky: 0xffffff, ground: 0x8a8580, ambient: 1.5, key: 2.0, at: [-1.6, 2.4, 3] },
  { sky: 0xffe2c4, ground: 0x4a4460, ambient: 1.0, key: 2.9, at: [3, 1.6, 1.6] },
  { sky: 0xb9ccff, ground: 0x24262e, ambient: 0.7, key: 2.6, at: [-2.6, 2.2, -1.6] },
];

/** Triangles of one object, with a normal per corner: smooth where faces meet flatter than `angle` degrees (0: every face flat). */
function corners(mesh, angle) {
  const smooth = Math.cos(angle * Math.PI / 180);
  const p = mesh.positions, tris = [], from = [], corner = [];
  mesh.faces.forEach((f, i) => { for (let k = 1; k + 1 < f.length; k++) { tris.push([f[0], f[k], f[k + 1]]); from.push(i); corner.push([0, k, k + 1]); } });
  const at = (i) => new THREE.Vector3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
  const area = tris.map(([a, b, c]) => at(b).sub(at(a)).cross(at(c).sub(at(a))));
  const unit = area.map((n) => n.clone().normalize()), near = new Map();
  tris.forEach((t, i) => t.forEach((v) => near.has(v) ? near.get(v).push(i) : near.set(v, [i])));
  const whole = [];         // flat: one normal for all of a face's triangles
  if (!angle) tris.forEach((t, i) => { (whole[from[i]] ??= new THREE.Vector3()).add(area[i]); });
  const normals = !angle ? tris.map((t, i) => Array(3).fill(whole[from[i]].clone().normalize())) : tris.map((t, i) => t.map((v) => near.get(v).reduce(
    (n, j) => unit[i].dot(unit[j]) > smooth ? n.add(area[j]) : n, new THREE.Vector3()).normalize()));
  return { tris, from, corner, normals, unit, at };
}

/** The drawn face lies on the skin seen from the front (the same rule as LowPoly Studio's
 *  decals), and only where the picture reaches: other programs repeat a picture past its edge. */
export function onFace(decal, region, normalZ, points) {
  if (!decal || region !== decal.region || normalZ <= 0.2) return false;
  return [0, 1].every((k) => {
    const at = points.map((p) => p[k]), half = decal.size[k] / 2;
    return Math.min(...at) < decal.center[k] + half && Math.max(...at) > decal.center[k] - half;
  });
}

/** The decal's rectangle grown to hold every face it touches, so that no uv leaves 0..1. */
export function wholeFaces(decal, points) {
  const lo = [], hi = [];
  for (const k of [0, 1]) {
    lo[k] = points.reduce((m, p) => Math.min(m, p[k]), decal.center[k] - decal.size[k] / 2);
    hi[k] = points.reduce((m, p) => Math.max(m, p[k]), decal.center[k] + decal.size[k] / 2);
  }
  return { center: lo.map((v, k) => (v + hi[k]) / 2), size: lo.map((v, k) => hi[k] - v) };
}

/** The face picture on the skin colour, filling that larger rectangle. */
export async function faceCanvas(project, decal, area, skin) {
  const img = new Image();
  img.src = project.images[decal.image];
  await img.decode();
  const size = [img.naturalWidth, img.naturalHeight], full = size.map((v, k) => Math.ceil(v * area.size[k] / decal.size[k] - 1e-6));
  const c = Object.assign(document.createElement('canvas'), { width: full[0], height: full[1] }), g = c.getContext('2d');
  const [w, h] = full.map((v, k) => v * decal.size[k] / area.size[k]);
  const x = (full[0] - w) / 2 + (decal.center[0] - area.center[0]) / area.size[0] * full[0];
  const y = (full[1] - h) / 2 - (decal.center[1] - area.center[1]) / area.size[1] * full[1];
  g.fillStyle = skin; g.fillRect(0, 0, c.width, c.height); g.drawImage(img, x, y, w, h);
  return c;
}

async function faceTexture(project, decal, area, skin) {
  const t = new THREE.CanvasTexture(await faceCanvas(project, decal, area, skin));
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

/** An object's Texture Paint: strands to be multiplied by the region's colour, or with `tint` already multiplied. */
export async function paintCanvas(project, paint, tint) {
  const img = new Image();
  img.src = project.images[paint.image];
  await img.decode();
  const c = Object.assign(document.createElement('canvas'), { width: paint.size, height: paint.size }), g = c.getContext('2d');
  g.drawImage(img, 0, 0, paint.size, paint.size);
  if (tint) {
    const d = g.getImageData(0, 0, c.width, c.height), linear = (v) => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    const table = new THREE.Color(tint).toArray().map((t) => Uint8Array.from({ length: 256 }, (_, v) => {
      const x = linear(v / 255) * t;
      return Math.round(255 * (x <= 0.0031308 ? x * 12.92 : 1.055 * x ** (1 / 2.4) - 0.055));
    }));
    for (let i = 0; i < d.data.length; i++) if (i % 4 < 3) d.data[i] = table[i % 4][d.data[i]];
    g.putImageData(d, 0, 0);
  }
  return c;
}

/** One mesh per material, points shared where position, normal and uv agree. */
export async function buildGroup(project) {
  const group = new THREE.Group(), color = Object.fromEntries(project.regions.map((r) => [r.id, r.color]));
  const region = Object.fromEntries(project.regions.map((r) => [r.id, r]));
  for (const o of project.objects) {
    const strands = o.paint && new THREE.CanvasTexture(await paintCanvas(project, o.paint));
    if (strands) { strands.colorSpace = THREE.SRGBColorSpace; strands.anisotropy = 8; strands.flipY = false; }
    const { tris, from, corner, normals, unit, at } = corners(o.mesh, project.settings.smoothAngle ?? 50), parts = new Map();
    const drawn = tris.map((t, i) => onFace(o.decal, o.mesh.regions[from[i]], unit[i].z, t.map((v) => at(v).toArray())));
    const area = o.decal && wholeFaces(o.decal, tris.flatMap((t, i) => drawn[i] ? t.map((v) => at(v).toArray()) : []));
    tris.forEach((t, i) => {
      const region = o.mesh.regions[from[i]], face = drawn[i], key = face ? `${region}:face` : region;
      if (!parts.has(key)) parts.set(key, { region, face, seen: new Map(), pos: [], nor: [], uv: [], index: [] });
      const q = parts.get(key);
      t.forEach((v, k) => {
        const spot = o.paint?.layout.uvs[from[i]].slice(corner[i][k] * 2, corner[i][k] * 2 + 2);
        const n = normals[i][k], id = `${v}/${n.x.toFixed(4)}/${n.y.toFixed(4)}/${n.z.toFixed(4)}/${spot}`;
        if (!q.seen.has(id)) {
          const a = at(v);
          q.seen.set(id, q.pos.length / 3); q.pos.push(a.x, a.y, a.z); q.nor.push(n.x, n.y, n.z);
          if (spot && !face) q.uv.push(spot[0], 1 - spot[1]);
          if (face) q.uv.push(...[(a.x - area.center[0]) / area.size[0] + 0.5, 0.5 - (a.y - area.center[1]) / area.size[1]].map((t) => Math.min(1, Math.max(0, t))));
        }
        q.index.push(q.seen.get(id));
      });
    });
    for (const q of parts.values()) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(q.pos, 3));
      g.setAttribute('normal', new THREE.Float32BufferAttribute(q.nor, 3));
      if (q.uv.length) g.setAttribute('uv', new THREE.Float32BufferAttribute(q.uv, 2));
      g.setIndex(q.index);
      const m = new THREE.MeshStandardMaterial({ name: q.face ? 'face' : q.region, color: color[q.region] ?? '#cccccc', roughness: 0.85 });
      if (q.face) { m.map = await faceTexture(project, o.decal, area, color[q.region]); m.map.flipY = false; m.color.set('#ffffff'); }
      else if (strands) {       // named and marked as LowPoly Studio exports it: the game dyes it by the region
        const { name, tintable } = region[q.region] ?? { name: q.region, tintable: false };
        m.name = `${name}_${o.name}`; m.map = strands; m.color.set(tintable ? color[q.region] : '#ffffff');
        m.userData = { region: q.region, tintable, texture: 'paint' };
      }
      const mesh = new THREE.Mesh(g, m);
      mesh.name = q.face ? `${o.name}_face` : `${o.name}_${q.region}`;
      mesh.userData = { region: q.region };
      mesh.castShadow = true; mesh.receiveShadow = !q.face && q.region !== 'skin';        // skin is lit evenly
      group.add(mesh);
    }
  }
  return group;
}

/** The faces' own edges, so that quads stay quads. */
function edges(project) {
  const out = [];
  for (const o of project.objects) {
    const p = o.mesh.positions, seen = new Set();
    for (const f of o.mesh.faces) f.forEach((a, i) => {
      const b = f[(i + 1) % f.length], k = a < b ? `${a},${b}` : `${b},${a}`;
      if (!seen.has(k)) { seen.add(k); for (const v of [a, b]) out.push(p[v * 3], p[v * 3 + 1], p[v * 3 + 2]); }
    });
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(out, 3));
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x0c0d10, transparent: true, opacity: 0.75 }));
}

function dispose(root) {
  root?.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
  root?.removeFromParent();
}

export class Viewer {
  constructor(canvas, gizmo) {
    this.canvas = canvas; this.gizmo = gizmo.getContext('2d');
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(LENS, 1, 0.01, 100);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.12, autoRotateSpeed: 2.5, minDistance: 0.15, maxDistance: 20 });
    this.hemi = new THREE.HemisphereLight(); this.key = new THREE.DirectionalLight();
    this.renderer.shadowMap.enabled = true; this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.dome = Array.from({ length: 7 }, (_, i) => {       // six lights round the sky and one straight above
      const l = new THREE.DirectionalLight(), a = i * Math.PI / 3 + 0.4;
      l.position.set(...(i < 6 ? [Math.sin(a) * 0.8, 0.6, Math.cos(a) * 0.8] : [0, 1, 0.01]));
      return l;
    });
    for (const l of [this.key, ...this.dome]) {
      l.castShadow = true; l.shadow.mapSize.setScalar(2048); l.shadow.radius = 3;
      l.shadow.autoUpdate = l === this.key;                 // the sky stands still: its shadows are drawn once
    }
    this.floor = new THREE.GridHelper(4, 40, 0x7a7d84, 0x44474d);
    this.floor.material.transparent = true; this.floor.material.opacity = 0.55;
    this.scene.add(this.hemi, this.key, this.key.target, ...this.dome.flatMap((l) => [l, l.target]), this.floor);
    this.look = 'color'; this.face = true; this.tall = 1.6; this.light(0); this.turn(20);
    // Drawn only when it would look different, and asleep between: the drawing takes the processor from the sculpting
    this.drawn = this.camera.clone();                       // where the eye was then: it goes on a little when the mouse lets go
    this.controls.addEventListener('change', () => this.wake());
    canvas.addEventListener('webglcontextrestored', () => this.redraw());
    new ResizeObserver(() => this.wake()).observe(canvas);
    addEventListener('resize', () => this.wake());          // also onto a screen with other dots
  }

  /** Look again whether there is something to draw, with the screen's next picture. */
  wake() {
    this.asked ||= requestAnimationFrame(() => { this.asked = 0; this.frame(); });
  }

  redraw() {
    this.stale = true;
    this.wake();
  }

  /** Go round the character by itself, or stop. */
  spin() {
    this.wake();
    return this.controls.autoRotate = !this.controls.autoRotate;
  }

  light(i = (this.lightAt + 1) % LIGHTS.length) {
    const l = LIGHTS[this.lightAt = i];
    this.hemi.color.set(l.sky); this.hemi.groundColor.set(l.ground); this.hemi.intensity = l.ambient;
    this.key.intensity = l.key; this.key.castShadow = !!l.dome;
    for (const d of this.dome) { d.visible = !!l.dome; d.intensity = (l.dome ?? 0) / this.dome.length; }
    this.paint();
    this.aim(this.camera);
    this.redraw();
  }

  /** Show or hide the grid on the floor. */
  grid() {
    this.redraw();
    return this.floor.visible = !this.floor.visible;
  }

  /** The lamp where the light has it: fixed, or before the eye of a camera. */
  aim(camera) {
    const l = LIGHTS[this.lightAt], at = new THREE.Vector3(...l.at);
    if (l.follows) {
      const back = camera.getWorldDirection(new THREE.Vector3()).negate(), up = new THREE.Vector3(0, 1, 0);
      const across = up.clone().cross(back).normalize();
      if (across.lengthSq() < 0.5) across.set(1, 0, 0);     // from straight above
      at.copy(across).multiplyScalar(l.at[0]).addScaledVector(across.cross(up), l.at[2]);
      at.y = l.at[1];
    }
    this.key.position.copy(this.key.target.position).addScaledVector(at.normalize(), this.reach ?? 3);
  }

  /** The lamps' shadows cover the whole character. */
  shade(box) {
    const middle = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2;
    this.reach = 2 * r;
    for (const l of [this.key, ...this.dome]) {
      if (l !== this.key) l.position.sub(l.target.position).setLength(this.reach).add(middle);
      l.target.position.copy(middle);
      Object.assign(l.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: r * 0.5, far: r * 3.5 });
      l.shadow.camera.updateProjectionMatrix();
      l.shadow.normalBias = r * 0.004; l.shadow.bias = -0.0004; l.shadow.needsUpdate = true;
    }
    this.aim(this.camera);
  }

  /** Look at the whole character from `degrees` round it: 0 = its front, 90 = its left side.
   *  Straight views are taken from far away: an arm reaching towards a near camera looks
   *  higher and larger than it is drawn in the picture. */
  turn(degrees) {
    const flat = degrees % 90 === 0, lens = flat ? 4 : LENS, times = Math.tan(LENS * Math.PI / 360) / Math.tan(lens * Math.PI / 360);
    const a = degrees * Math.PI / 180, far = this.tall * 2.5 * times;
    Object.assign(this.camera, { fov: lens, near: 0.01 * times, far: 100 * times });
    this.camera.updateProjectionMatrix();
    Object.assign(this.controls, { minDistance: 0.15 * times, maxDistance: 20 * times });
    this.controls.target.set(0, this.tall * 0.5, 0);
    this.camera.position.set(Math.sin(a) * far, this.tall * (flat ? 0.5 : 0.56), Math.cos(a) * far);
    this.controls.update();
    this.redraw();
  }

  async show(project, report) {
    const next = project && await buildGroup(project);
    for (const o of [this.group, this.lines, this.cuts, this.marks]) dispose(o);
    this.group = this.lines = this.cuts = this.marks = null;
    this.project = project; this.redraw();
    if (!project) return;
    this.group = next; this.lines = edges(project); this.lines.visible = !!this.wire;
    const box = new THREE.Box3().setFromObject(next), sized = this.tall;
    this.tall = box.max.y;
    this.cuts = this.joints(project.objects[0].skin?.cuts ?? [], box.max.z + 0.02); this.cuts.visible = !!this.showJoints;
    this.marks = this.faults(report?.crossings ?? []); this.marks.visible = !!this.showFaults;
    this.scene.add(this.group, this.lines, this.cuts, this.marks);
    this.shade(box);
    this.paint();
    if (Math.abs(sized - this.tall) > 0.01) this.turn(20);
  }

  joints(cuts, z) {
    const g = new THREE.Group();
    for (const c of cuts) {
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(c.points.map(([x, y]) => new THREE.Vector3(x, y, z))),
        new THREE.LineBasicMaterial({ color: 0xf8cf0a, depthTest: false, transparent: true }));
      const [a, b] = c.points;
      const dot = new THREE.Mesh(new THREE.SphereGeometry(this.tall * 0.007, 12, 8), new THREE.MeshBasicMaterial({ color: 0xff3b5c, depthTest: false, transparent: true }));
      dot.position.set((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0);
      line.renderOrder = 2; dot.renderOrder = 3;
      g.add(line, dot);
    }
    return g;
  }

  faults(points) {
    const g = new THREE.Group();
    for (const p of points) {
      const dot = new THREE.Mesh(new THREE.SphereGeometry(this.tall * 0.0025, 12, 8), new THREE.MeshBasicMaterial({ color: 0xff3b3b, depthTest: false, transparent: true, opacity: 0.8 }));
      dot.position.set(...p); dot.renderOrder = 4; g.add(dot);
    }
    return g;
  }

  paint() {
    if (!this.group) return;
    const base = Object.fromEntries(this.project.regions.map((r) => [r.id, r.color]));
    const loud = ['#e8a33d', '#4c9be8', '#8d6be0', '#5cc58a', '#e0637c', '#b9bdc4'], ids = this.project.regions.map((r) => r.id);
    this.group.children.forEach((m) => {
      const { region } = m.userData, face = m.name.endsWith('_face');
      m.material.userData.map ??= m.material.map;
      const strands = m.material.userData.texture === 'paint';
      const map = (strands || face && this.face) && this.look === 'color' ? m.material.userData.map : null;
      if (!!m.material.map !== !!map) { m.material.map = map; m.material.needsUpdate = true; }
      m.material.color.set(map && !(strands && m.material.userData.tintable) ? '#ffffff' : this.look === 'clay' ? '#c9cbd0' : this.look === 'part' ? loud[ids.indexOf(region) % loud.length] : base[region]);
      // Skin in the pictures' light is even: what looks at the eye has its own colour, what turns away is warmer and only a little
      // darker. Clothes that were painted from a picture have its shades already: they get half of them again.
      const q = m.material, skin = face || region.startsWith('skin'), worn = strands && !q.userData.tintable;
      const even = this.look === 'color' && (skin || worn) ? (LIGHTS[this.lightAt].even ?? 0) * (skin ? 1 : 0.75) : 0;
      q.emissive.copy(q.color).multiply(skin ? new THREE.Color(1, 0.93, 0.9) : new THREE.Color(1, 1, 1)).multiplyScalar(even); q.color.multiplyScalar(1 - 0.83 * even);
      if (even && q.emissiveMap !== map) { q.emissiveMap = map; q.needsUpdate = true; }
    });
  }

  set({ look = this.look, face = this.face, wire = this.wire, joints = this.showJoints, faults = this.showFaults }) {
    Object.assign(this, { look, face, wire, showJoints: joints, showFaults: faults });
    if (this.lines) this.lines.visible = !!wire;
    if (this.cuts) this.cuts.visible = !!joints;
    if (this.marks) this.marks.visible = !!faults;
    this.paint();
    this.redraw();
  }

  frame() {
    const { clientWidth: w, clientHeight: h } = this.canvas, dots = Math.min(devicePixelRatio, 2);
    if (!w || !h) return;
    if (this.w !== w || this.h !== h || this.dots !== dots) {
      Object.assign(this, { w, h, dots, stale: true });
      this.renderer.setPixelRatio(dots);
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    }
    this.controls.update();
    const { position, quaternion } = this.camera;
    if (!this.stale && position.distanceTo(this.drawn.position) + quaternion.angleTo(this.drawn.quaternion) < 1e-6) return;
    this.stale = false; this.drawn.position.copy(position); this.drawn.quaternion.copy(quaternion);
    this.aim(this.camera);
    this.renderer.render(this.scene, this.camera);
    this.axes();
    this.wake();                    // it may still be turning
  }

  axes() {
    const g = this.gizmo, inv = this.camera.quaternion.clone().invert();
    g.clearRect(0, 0, 160, 160);
    const list = [['X', 1, 0, 0, '#ff4d6a'], ['Y', 0, 1, 0, '#93c93d'], ['Z', 0, 0, 1, '#4c9be8']]
      .flatMap(([n, x, y, z, c]) => [[n, x, y, z, c], ['', -x, -y, -z, c]])
      .map(([n, x, y, z, c]) => ({ n, c, v: new THREE.Vector3(x, y, z).applyQuaternion(inv) })).sort((a, b) => a.v.z - b.v.z);
    g.lineWidth = 5; g.font = '700 19px Segoe UI'; g.textAlign = 'center'; g.textBaseline = 'middle';
    for (const { n, c, v } of list) {
      const x = 80 + v.x * 56, y = 80 - v.y * 56;
      g.strokeStyle = g.fillStyle = c;
      if (n) { g.beginPath(); g.moveTo(80, 80); g.lineTo(x, y); g.stroke(); }
      g.globalAlpha = n ? 1 : 0.35; g.beginPath(); g.arc(x, y, n ? 15 : 9, 0, 7); g.fill(); g.globalAlpha = 1;
      if (n) { g.fillStyle = '#111'; g.fillText(n, x, y + 1); }
    }
  }

  /** A square picture of the character, without grid and marks. */
  async picture(size, degrees) {
    const camera = this.camera.clone(), hidden = [this.floor, this.lines, this.cuts, this.marks].filter((o) => o?.visible);
    if (degrees !== undefined) {
      const a = degrees * Math.PI / 180, far = this.tall * 2.35;
      Object.assign(camera, { fov: LENS, near: 0.01, far: 100 });
      camera.position.set(Math.sin(a) * far, this.tall * 0.56, Math.cos(a) * far);
      camera.lookAt(0, this.tall * 0.5, 0);
      hidden.forEach((o) => { o.visible = false; });
    }
    camera.aspect = 1; camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(1); this.renderer.setSize(size, size, false);
    camera.updateMatrixWorld(); this.aim(camera);
    this.renderer.render(this.scene, camera);
    const blob = new Promise((r) => this.canvas.toBlob(r, 'image/png'));   // reads the canvas now
    if (degrees !== undefined) hidden.forEach((o) => { o.visible = true; });
    this.w = 0; this.frame();       // back to the window's size before anything is shown
    return blob;
  }
}
