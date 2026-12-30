"""Pictures of the finished bare character: out/<id>/views.png and turn.png.

    blender -b --factory-startup -P render_views.py -- --character <id> [--style <hair>]

views.png: front, side and back at one scale, without edges, to draw hair,
clothes and shoes over. views.json tells where metres land in it. turn.png: the
model from other angles, with its edges, for checking. With --style, the project
with that hair, and the pictures are called <hair>_views.png and so on.
"""
import base64
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Euler, Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subject import NAME, OUT

STYLE = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else ""
PRE = f"{STYLE}_" if STYLE else ""
data = json.loads((OUT / (f"{NAME}_{STYLE}.lowpoly.json" if STYLE else f"{NAME}.lowpoly.json")).read_text("utf8"))
TALL = data["settings"]["characterHeight"]
scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def linear(hex_color):
    v = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in v]


def material(name, color, image=None, multiply=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    b = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = 0.85
    if image:
        t = nodes.new("ShaderNodeTexImage")
        t.image, t.extension = image, "CLIP"
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        if multiply:            # painted strands: a share of the region's colour
            mix.blend_type, mix.inputs[0].default_value = "MULTIPLY", 1
        rgba = [s for s in mix.inputs if s.type == "RGBA"]
        rgba[0].default_value = (*color, 1)
        links.new(t.outputs["Color"], rgba[1])
        if not multiply:
            links.new(t.outputs["Alpha"], mix.inputs[0])
        links.new(next(s for s in mix.outputs if s.type == "RGBA"), b.inputs["Base Color"])
    return m


colour = {r["id"]: linear(r["color"]) for r in data["regions"]}
body = data["objects"][0]
q, faces, regions, corners = [], [], [], []
for o in data["objects"]:
    start = len(q) // 3
    q += o["mesh"]["positions"]
    faces += [[i + start for i in f] for f in o["mesh"]["faces"]]
    paint = o.get("paint")      # its material is the region's with the object's picture
    regions += [f"{r} {o['name']}" if paint else r for r in o["mesh"]["regions"]]
    corners += paint["layout"]["uvs"] if paint else [None] * len(o["mesh"]["faces"])
me = bpy.data.meshes.new("body")
# Y up, facing +Z  ->  Blender's Z up, facing -Y
me.from_pydata([(q[i], -q[i + 2], q[i + 1]) for i in range(0, len(q), 3)], [], faces)
slots = sorted(set(regions))
tinted = {r["id"]: r["tintable"] for r in data["regions"]}
for r in slots:
    region, _, owner = r.partition(" ")
    image = None
    if owner:
        file = Path(tempfile.gettempdir()) / f"sculpt_{NAME}_{owner}.png"
        file.write_bytes(base64.b64decode(data["images"][next(o for o in data["objects"] if o["name"] == owner)["paint"]["image"]].split(",")[1]))
        image = bpy.data.images.load(str(file))
    me.materials.append(material(r, colour[region] if not owner or tinted[region] else (1, 1, 1), image, bool(owner)))
for f, r in zip(me.polygons, regions):
    f.material_index, f.use_smooth = slots.index(r), not data["settings"]["flatShading"]
if not data["settings"]["flatShading"]:
    me.set_sharp_from_angle(angle=math.radians(50))
d = body["decal"]
file = Path(tempfile.gettempdir()) / f"sculpt_{NAME}_face.png"
file.write_bytes(base64.b64decode(data["images"][d["image"]].split(",")[1]))
me.materials.append(material("face", colour["skin"], bpy.data.images.load(str(file))))
uv = me.uv_layers.new()
for f, c in zip(me.polygons, corners):
    if c:
        for k, i in enumerate(f.loop_indices):
            uv.data[i].uv = c[2 * k:2 * k + 2]
for f in me.polygons:       # the same rule as the Studio's decal.ts
    if f.normal.y < -0.2 and slots[f.material_index] == d["region"]:
        f.material_index = len(slots)
        for i in f.loop_indices:
            v = me.vertices[me.loops[i].vertex_index].co
            uv.data[i].uv = ((v.x - d["center"][0]) / d["size"][0] + 0.5,
                             (v.z - d["center"][1]) / d["size"][1] + 0.5)
ink = material("ink", (0.02, 0.02, 0.03))
me.materials.append(ink)

for power, rot in ((1.5, (55, 0, -25)), (0.5, (65, 0, 55))):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy, light.use_shadow = power, False
    o = bpy.data.objects.new("sun", light)
    o.rotation_euler = [math.radians(a) for a in rot]
    scene.collection.objects.link(o)
world = bpy.data.worlds.new("w")
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.85, 0.88, 0.92, 1), 0.55
scene.world = world
cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
eye = bpy.data.objects.new("cam", cam)
scene.collection.objects.link(eye)
scene.camera = eye
scene.view_settings.view_transform = "Standard"
scene.eevee.taa_render_samples = 32


def shot(file, views, gap, tall_px, wire, low=-0.06 * TALL, high=1.06 * TALL):
    """One row of the character turned about its axis, standing on one floor."""
    shown = []
    x = gap
    for name, turn, tilt in views:
        turned = (Euler((math.radians(tilt), 0, 0)).to_matrix() @ Euler((0, 0, math.radians(turn))).to_matrix())
        xs = [q.x for q in (turned @ v.co for v in me.vertices) if q.z > low and (not STYLE or low < 0 or abs(q.x) < 0.13 * TALL)]
        x -= min(xs)
        o = bpy.data.objects.new(name, me)
        o.matrix_world = Matrix.Translation((x, 0, 0)) @ turned.to_4x4()
        scene.collection.objects.link(o)
        if wire:
            w = o.modifiers.new("edges", "WIREFRAME")
            w.thickness, w.use_replace, w.material_offset, w.offset = 0.0018 * TALL, False, len(slots) + 1, 0
        shown.append((name, x, o))
        x += max(xs) + gap
    scale = tall_px / (high - low)
    scene.render.resolution_x, scene.render.resolution_y = round(x * scale), tall_px
    cam.sensor_fit = "HORIZONTAL"
    cam.ortho_scale = x
    eye.location, eye.rotation_euler = (x / 2, -5, (low + high) / 2), (math.pi / 2, 0, 0)
    scene.render.filepath = str(OUT / (PRE + file))
    bpy.ops.render.render(write_still=True)
    for _, _, o in shown:
        bpy.data.objects.remove(o)
    return {"pixels_per_metre": scale, "floor_row": high * scale,
            "middle_column": {n: at * scale for n, at, _ in shown}}


if STYLE:
    shot("head.png", [("front", 0, 0), ("turned", 40, 8), ("side", 90, 0), ("rear", 140, 8), ("back", 180, 0)],
         0.02 * TALL, 800, False, 0.7 * TALL, 1.06 * TALL)
if "--head-only" not in sys.argv:
    place = shot("views.png", [("front", 0, 0), ("side", 90, 0), ("back", 180, 0)], 0.09 * TALL, 1600, False)
    (OUT / f"{PRE}views.json").write_text(json.dumps(place, indent=1), "utf8")
    shot("turn.png", [("a", 35, 8), ("b", 0, 0), ("c", 145, 8)], 0.05 * TALL, 1000, True)
