"""Runs inside Blender: fewer triangles where the form is calm, and a texture layout.

blender -b --factory-startup --python-exit-code 1 -P real_reduce.py -- <id> <triangles>
out/<id>/fine.npz -> out/<id>/low.npz (p, t, uv per corner)
"""
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np

name, want = sys.argv[sys.argv.index("--") + 1:][:2]
source = sys.argv[sys.argv.index("--") + 3] if len(sys.argv) > sys.argv.index("--") + 3 else "fine"
out = Path(__file__).parent / "out" / name
t0 = time.time()
d = np.load(out / f"{source}.npz")
p, t = d["p"], d["t"]
care, dense = d["care"], d["dense"]              # per point: how much it matters; texture density
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
mesh = bpy.data.meshes.new("skin")
mesh.vertices.add(len(p))
mesh.vertices.foreach_set("co", (p * 0.01).astype(np.float32).ravel())
mesh.loops.add(len(t) * 3)
mesh.loops.foreach_set("vertex_index", t.astype(np.int32).ravel())
mesh.polygons.add(len(t))
mesh.polygons.foreach_set("loop_start", np.arange(len(t), dtype=np.int32) * 3)
mesh.update(calc_edges=True)
ob = bpy.data.objects.new("skin", mesh)
bpy.context.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
group = ob.vertex_groups.new(name="calm")
for level in np.unique(np.round(care, 2)):
    group.add(np.nonzero(np.round(care, 2) == level)[0].tolist(), float(1 - level), "REPLACE")
m = ob.modifiers.new("less", "DECIMATE")
m.ratio, m.vertex_group, m.vertex_group_factor = float(want) / len(t), "calm", 1.0
bpy.ops.object.modifier_apply(modifier="less")
mesh = ob.data
print("triangles", len(mesh.polygons), f"{time.time() - t0:.0f} s", flush=True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.quads_convert_to_tris()
bpy.ops.object.mode_set(mode="OBJECT")
low = np.empty(len(mesh.vertices) * 3, np.float32)
mesh.vertices.foreach_get("co", low)
low = low.reshape(-1, 3) * 100
# texture density from the nearest fine point
from mathutils import kdtree
step = 7
tree = kdtree.KDTree(len(range(0, len(p), step)))
for i in range(0, len(p), step):
    tree.insert(p[i], i)
tree.balance()
near = np.array([tree.find(v)[1] for v in low])
group_of = dense[near]
piece = d["part"][near] if "part" in d else np.zeros(len(near), int)     # parts that lie over each other in a view
tri = np.empty(len(mesh.loops), np.int32)
mesh.loops.foreach_get("vertex_index", tri)
part_of = np.median(piece[tri.reshape(-1, 3)], axis=1).astype(int)
bpy.ops.object.mode_set(mode="EDIT")
for part in np.unique(part_of):
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh.polygons.foreach_set("select", part_of == part)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(angle_limit=np.radians(62), island_margin=0.0, area_weight=0.6)
bpy.ops.mesh.select_all(action="SELECT")
print("unwrapped", f"{time.time() - t0:.0f} s", flush=True)
bm = bmesh.from_edit_mesh(mesh)
uv = bm.loops.layers.uv.active
bm.faces.ensure_lookup_table()
# islands: faces joined by edges whose corners agree
seen, islands = set(), []
for f in bm.faces:
    if f.index in seen:
        continue
    todo, isle = [f], []
    seen.add(f.index)
    while todo:
        g = todo.pop()
        isle.append(g)
        for l in g.loops:
            for o in (l.link_loop_radial_next,):
                if o is l or o.face.index in seen or part_of[o.face.index] != part_of[g.index]:
                    continue
                if (l[uv].uv - o.link_loop_next[uv].uv).length < 1e-6 and (l.link_loop_next[uv].uv - o[uv].uv).length < 1e-6:
                    seen.add(o.face.index)
                    todo.append(o.face)
    islands.append(isle)


def folded(isle):
    """Faces of an island that lie over others of it: each needs a place of its own."""
    q = np.array([[l[uv].uv for l in f.loops] for f in isle], float)
    if len(q) < 2:
        return []
    m = q.mean(1, keepdims=True)
    q = m + (q - m) * 0.97                                                          # neighbours only touch
    lo, hi = q.min(1), q.max(1)
    order = np.argsort(lo[:, 0])
    pairs = []
    for n, i in enumerate(order):
        j = order[n + 1:n + 1 + np.searchsorted(lo[order[n + 1:], 0], hi[i, 0])]
        j = j[(lo[j, 1] < hi[i, 1]) & (hi[j, 1] > lo[i, 1])]
        pairs.append(np.stack([np.full(len(j), i), j], 1))
    pairs = np.concatenate(pairs)
    a, b = q[pairs[:, 0]], q[pairs[:, 1]]
    apart = np.zeros(len(pairs), bool)
    for s in (a, b):
        for k in range(3):                                                          # a line along one of their sides that parts them
            e = s[:, (k + 1) % 3] - s[:, k]
            n = np.stack([-e[:, 1], e[:, 0]], 1)[:, :, None]
            u, v = (a @ n)[..., 0], (b @ n)[..., 0]
            apart |= (u.max(1) <= v.min(1)) | (v.max(1) <= u.min(1))
    pairs, out = pairs[~apart], []
    while len(pairs):
        worst = np.bincount(pairs.ravel()).argmax()
        out.append(worst)
        pairs = pairs[(pairs != worst).all(1)]
    return out


for isle in islands[:]:
    over = set(folded(isle))
    islands += [[isle[i]] for i in over]
    isle[:] = [f for i, f in enumerate(isle) if i not in over]
print("islands", len(islands), flush=True)
def area2(f):
    a, b, c = (l[uv].uv for l in f.loops)
    return ((b - a).x * (c - a).y - (b - a).y * (c - a).x) / 2


# each island turned to its narrowest box, then stacked from the tallest down
pieces = []
for isle in islands:
    k = float(np.mean([group_of[v.index] for f in isle for v in f.verts]))
    k *= (sum(f.calc_area() for f in isle) / max(sum(abs(area2(f)) for f in isle), 1e-12)) ** 0.5       # smart_project fills its square each time
    loops = [l for f in isle for l in f.loops]
    q = np.array([l[uv].uv for l in loops]) * k
    best = min(np.radians(np.arange(0, 90, 3)), key=lambda a: np.prod(np.ptp(q @ [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], axis=0)))
    q = q @ [[np.cos(best), -np.sin(best)], [np.sin(best), np.cos(best)]]
    q -= q.min(0)
    if q[:, 0].max() > q[:, 1].max():
        q = np.stack([q[:, 1].max() - q[:, 1], q[:, 0]], 1)
    pieces.append((loops, q))
pieces.sort(key=lambda e: -e[1][:, 1].max())
GRID, GAP = 1024, 2
TALL = int(GRID * (float(d["tall"]) if "tall" in d else 1))            # how much of the picture this mesh may use


def pack(scale):
    top, places = np.zeros(GRID, int), []
    for _, q in pieces:
        w, h = np.ceil(q.max(0) * scale * GRID).astype(int) + GAP
        if w >= GRID:
            return None
        high = np.lib.stride_tricks.sliding_window_view(top, w).max(1)
        x = int(high.argmin())
        if high[x] + h > TALL:
            return None
        places.append((x, high[x]))
        top[x:x + w] = high[x] + h
    return places


lo, hi = 0.0, 4.0
for _ in range(18):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if pack(mid) else (lo, mid)
for (loops, q), at in zip(pieces, pack(lo)):
    q = q * lo + (np.array(at) + GAP / 2) / GRID
    for l, c in zip(loops, q):
        l[uv].uv = c
bmesh.update_edit_mesh(mesh)
bpy.ops.object.mode_set(mode="OBJECT")
tri = np.empty(len(mesh.loops), np.int32)
mesh.loops.foreach_get("vertex_index", tri)
co = np.empty(len(mesh.loops) * 2, np.float32)
mesh.uv_layers.active.data.foreach_get("uv", co)
np.savez(out / f"{source}_low.npz", p=low, t=tri.reshape(-1, 3), uv=co.reshape(-1, 3, 2))
print("done", f"{time.time() - t0:.0f} s", flush=True)
