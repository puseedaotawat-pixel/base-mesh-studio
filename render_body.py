"""The body over the reference picture, and with the head from every side.

    blender -b --factory-startup -P render_body.py -- --character <id>

writes out/<id>/body.png. The head is only set on top here, not joined.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import subject
from subject import CHIN, FLOOR, FRONT_X, OUT, SCALE as S

scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
TALL = subject.DATA["height"]


def material(name, color, emit=False, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, links = m.node_tree.nodes, m.node_tree.links
    if emit:
        n.clear()
        e = n.new("ShaderNodeEmission")
        links.new(e.outputs[0], n.new("ShaderNodeOutputMaterial").inputs[0])
        if image:
            t = n.new("ShaderNodeTexImage")
            t.image = image
            links.new(t.outputs["Color"], e.inputs["Color"])
        else:
            e.inputs["Color"].default_value = (*color, 1)
    else:
        b = next(x for x in n if x.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Roughness"].default_value = 0.7
    return m


ink = material("ink", (0.03, 0.03, 0.04), True)
skin = material("skin", (0.80, 0.55, 0.45))
suit = material("suit", (0.33, 0.38, 0.50))


def add(name, data, matrix):
    o = bpy.data.objects.new(name, data)
    o.matrix_world = matrix
    scene.collection.objects.link(o)
    return o


UP = Euler((math.pi / 2, 0, 0)).to_matrix().to_4x4()


def label(text, x, z):
    c = bpy.data.curves.new(text, "FONT")
    c.body, c.size, c.align_x = text, 0.035, "CENTER"
    c.materials.append(ink)
    add(text, c, Matrix.Translation((x, 0, z)) @ UP)


# ---- the picture with the mesh's outline on it
raw = np.load(OUT / "front.npy")
edges = np.load(OUT / "body_overlay.npz")
ZOOM = 2


def overlay(view):
    img = (raw * 0.6 + 100).astype(np.uint8).repeat(ZOOM, 0).repeat(ZOOM, 1)

    def draw(p):
        for u, v in (subject.from_frame(view, p) * ZOOM).astype(int):
            img[max(v - 1, 0):v + 1, max(u - 1, 0):u + 1] = (230, 20, 40)
    for key in edges.files:
        if key.startswith(view):
            e = edges[key]
            if view == "front":
                draw(e * (1, 1) + (FRONT_X, 0))
                draw(e * (-1, 1) + (FRONT_X, 0))
            else:
                draw(e)
    v = subject.DATA["views"][view]["measure"]
    x0, y0, x1, y1 = (int(c) * ZOOM for c in v["box"])
    pad = 12 * ZOOM
    return img[max(y0 - pad, 0):y1 + pad, max(x0 - pad, 0):x1 + pad]


x = 0.05
for view in ("front", "side"):
    img = overlay(view)
    h, w = img.shape[:2]
    image = bpy.data.images.new(view, w, h)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = img[::-1] / 255
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    H = 1.0
    W = H * w / h
    me = bpy.data.meshes.new(view)
    me.from_pydata([(0, 0, 0), (W, 0, 0), (W, 0, H), (0, 0, H)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for l, co in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        l.uv = co
    me.materials.append(material(view, None, True, image))
    add(view, me, Matrix.Translation((x, 0, 0)))
    label(f"{view.capitalize()} over reference", x + W / 2, H + 0.03)
    x += W + 0.08

PICTURES = x

# ---- the model
body = json.loads((OUT / "body.json").read_text("utf8"))
p = np.array(body["positions"]).reshape(-1, 3)
faces, regions = list(body["faces"]), list(body["regions"])
# Only for the picture: run the neck on up into the head
ring = body["neck"]
# The ring below gives the neck's direction
lean = (p[ring].mean(0) - p[[i + 20 for i in ring]].mean(0))
lean = lean / lean[1]
rise = (FLOOR - (CHIN - 38)) * S - p[ring, 1].mean()
middle = p[ring].mean(0)
q = (p[ring] - middle) * (0.9, 1, 0.9) + middle + lean * rise
faces += [[ring[i], ring[(i + 1) % 20], len(p) + (i + 1) % 20, len(p) + i] for i in range(20)]
regions += [regions[0]] * 20
p = np.concatenate([p, q])
head = np.load(OUT / "refined.npz")
faces += (head["quads"] + len(p)).tolist()
regions += ["skin"] * len(head["quads"])
p = np.concatenate([p, head["p"]])

me = bpy.data.meshes.new("body")
me.from_pydata([(a, -c, b) for a, b, c in p], [], faces)
for m in (skin, suit, ink):
    me.materials.append(m)
for f, r in zip(me.polygons, regions):
    f.material_index = 1 if r == "suit" else 0
    f.use_smooth = True
K = 1.0 / TALL
x = 0.42
for name, turn, tilt, wire in (("Front", 0, 0, True), ("3/4", 35, 6, True), ("Side", 90, 0, True),
                               ("3/4 without edges", 35, 6, False), ("Back 3/4", 215, 6, False)):
    o = add(name, me, Matrix.Translation((x, 0, -1.15)) @ Matrix.Scale(K, 4)
            @ Euler((math.radians(tilt), 0, 0)).to_matrix().to_4x4()
            @ Euler((0, 0, math.radians(turn))).to_matrix().to_4x4())
    if wire:
        w = o.modifiers.new("edges", "WIREFRAME")
        w.thickness, w.use_replace, w.material_offset, w.offset = 0.0025 * TALL, False, 2, 0
    label(name, x, -0.08)
    x += 0.62 if name == "3/4" else 0.72 if name == "Front" else 0.6 if name == "Side" else 0.74
WIDE = x - 0.35
# Close-ups: the right hand and foot
part = np.array(body["parts"])
q = np.array(body["positions"]).reshape(-1, 3)
x = PICTURES + 0.12
for name, use, turn, tilt, size in (("Hand from above", "hand", 0, 62, 0.62), ("Hand from the front", "hand", 0, 0, 0.62),
                                    ("Foot", "foot", 50, 15, 0.42)):
    keep = [f for f, k in zip(body["faces"], part) if k == use and q[f][:, 0].mean() > 0]
    ids = sorted({i for f in keep for i in f})
    new = {o: k for k, o in enumerate(ids)}
    c = (q[ids].min(0) + q[ids].max(0)) / 2
    m2 = bpy.data.meshes.new(name)
    m2.from_pydata([(a, -d, b) for a, b, d in q[ids] - c], [], [[new[i] for i in f] for f in keep])
    m2.materials.append(skin)
    m2.materials.append(ink)
    o = add(name, m2, Matrix.Translation((x + 0.3, 0, 0.5)) @ Matrix.Scale(size / np.ptp(q[ids], 0).max(), 4)
            @ Euler((math.radians(tilt), 0, 0)).to_matrix().to_4x4()
            @ Euler((0, 0, math.radians(turn))).to_matrix().to_4x4())
    w = o.modifiers.new("edges", "WIREFRAME")
    w.thickness, w.use_replace, w.material_offset, w.offset = 0.012 * np.ptp(q[ids], 0).max(), False, 1, 0
    label(name, x + 0.3, 1.03)
    x += 0.7 if name == "Hand from above" else 0.6

for power, rot in ((3.0, (50, 0, -40)), (0.8, (60, 0, 60))):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy, light.use_shadow = power, False
    add("sun", light, Euler([math.radians(a) for a in rot]).to_matrix().to_4x4())
world = bpy.data.worlds.new("w")
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.8, 0.85, 0.9, 1), 0.55
scene.world = world
cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", WIDE + 0.05
scene.camera = add("cam", cam, Matrix.Translation((WIDE / 2, -4, -0.07)) @ UP)
scene.render.resolution_x = 2000
scene.render.resolution_y = int(2000 * 2.32 / (WIDE + 0.05))
scene.view_settings.view_transform = "Standard"
scene.eevee.taa_render_samples = 16
scene.render.filepath = str(OUT / "body.png")
bpy.ops.render.render(write_still=True)
