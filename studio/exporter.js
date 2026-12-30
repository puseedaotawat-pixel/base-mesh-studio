// Files for other programs, made from a LowPoly Studio project.
import { GLTFExporter } from '/vendor/GLTFExporter.js';
import { buildGroup, faceCanvas, onFace, paintCanvas, wholeFaces } from '/ui/viewer.js';

/** Linear, as Blender reads and writes the colours of .mtl files. */
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
  .map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4).toFixed(4)).join(' ');

export async function glb(project) {
  const group = await buildGroup(project);
  group.name = 'Character';
  const data = await new GLTFExporter().parseAsync(group, { binary: true });
  return new Blob([data], { type: 'model/gltf-binary' });
}

/** OBJ keeps the quads. Returns [file name, blob] pairs. */
export async function obj(project, name) {
  const color = Object.fromEntries(project.regions.map((r) => [r.id, r.color])), used = new Set(), pictured = new Map([['face', 'face']]), pictures = [];
  const text = ['# Base Mesh Studio, metres, Y up', `mtllib ${name}.mtl`];
  const dyed = Object.fromEntries(project.regions.map((r) => [r.id, r.tintable]));
  let v0 = 1, t0 = 1;
  for (const o of project.objects) {
    const p = o.mesh.positions, d = o.decal, point = (i) => p.slice(i * 3, i * 3 + 3);
    text.push(`o ${o.name}`);
    for (let i = 0; i < p.length; i += 3) text.push(`v ${p[i]} ${p[i + 1]} ${p[i + 2]}`);
    const drawn = o.mesh.faces.map((f, i) => {
      const [a, b, c] = [point(f[0]), point(f[1]), point(f[2])], u = b.map((x, k) => x - a[k]), w = c.map((x, k) => x - a[k]);
      const n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      return onFace(d, o.mesh.regions[i], n[2] / Math.hypot(...n), f.map(point));
    });
    if (d) {
      const area = wholeFaces(d, o.mesh.faces.flatMap((f, i) => drawn[i] ? f.map(point) : [])), at = (i, k) => Math.min(1, Math.max(0, (p[i + k] - area.center[k]) / area.size[k] + 0.5)).toFixed(6);
      pictures.push(['face', await faceCanvas(project, d, area, color[d.region])]);
      for (let i = 0; i < p.length; i += 3) text.push(`vt ${at(i, 0)} ${at(i, 1)}`);
      text.push('vt 0 0');        // plain skin colour: the rest of the skin takes it from there, to match the face
      pictured.set(d.region, 'face');
    }
    const spots = [];           // Texture Paint: a corner of its own for every corner
    if (o.paint) {
      let at = t0;
      for (const uv of o.paint.layout.uvs) { spots.push(at); at += uv.length / 2; for (let i = 0; i < uv.length; i += 2) text.push(`vt ${uv[i].toFixed(6)} ${uv[i + 1].toFixed(6)}`); }
      for (const m of new Set(o.mesh.regions)) {
        pictured.set(`${m}_${o.name}`, `${m}_${o.name}`);
        pictures.push([`${m}_${o.name}`, await paintCanvas(project, o.paint, dyed[m] ? color[m] : null)]);
      }
      t0 = at;
    }
    const byMaterial = new Map();
    o.mesh.faces.forEach((f, i) => {
      const m = drawn[i] ? 'face' : o.paint ? `${o.mesh.regions[i]}_${o.name}` : o.mesh.regions[i];
      if (!byMaterial.has(m)) byMaterial.set(m, []);
      byMaterial.get(m).push(`f ${f.map((q, k) => o.paint ? `${q + v0}/${spots[i] + k}` : m === 'face' ? `${q + v0}/${q + t0}` : d && m === d.region ? `${q + v0}/${p.length / 3 + t0}` : q + v0).join(' ')}`);
    });
    text.push('s 1');
    for (const [m, list] of byMaterial) { used.add(m); text.push(`usemtl ${m}`, ...list); }
    v0 += p.length / 3; if (d) t0 += p.length / 3 + 1;
  }
  const mtl = [...used].map((m) => `newmtl ${m}\nKd ${pictured.has(m) ? '1 1 1' : rgb(color[m] ?? '#cccccc')}\nKs 0 0 0${pictured.has(m) ? `\nmap_Kd ${name}_${pictured.get(m)}.png` : ''}\n`);
  const out = [[`${name}.obj`, new Blob([text.join('\n') + '\n'])], [`${name}.mtl`, new Blob([mtl.join('\n')])]];
  for (const [n, c] of pictures) out.push([`${name}_${n}.png`, await new Promise((r) => c.toBlob(r, 'image/png'))]);
  return out;
}
