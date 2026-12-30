"""Overlay the outline on the reference and render the form.

    blender -b --factory-startup -P render_skull.py -- [head|template|refined] --character <id>

writes out/<id>/skull.png, head.png, template.png or refined.png.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import subject
from subject import OUT

ZOOM = 4
NAME = next((n for n in ("head", "template", "refined") if n in sys.argv), "skull")
# Same windows as skull.py; the front view is measured from its middle column
WINDOW = {"front": (-120, 60, 120, 320), "side": (550, 60, 790, 320)}
MIDDLE = {"front": 303.5, "side": 0}
RED, BLUE, ORANGE = (230, 20, 40), (30, 80, 255), (255, 140, 0)

scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def emission(name, color=None, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, links = m.node_tree.nodes, m.node_tree.links
    n.clear()
    e = n.new("ShaderNodeEmission")
    links.new(e.outputs[0], n.new("ShaderNodeOutputMaterial").inputs[0])
    if image:
        t = n.new("ShaderNodeTexImage")
        t.image = image
        links.new(t.outputs["Color"], e.inputs["Color"])
    else:
        e.inputs["Color"].default_value = (*color, 1)
    return m


ink = emission("ink", (0.03, 0.03, 0.04))
clay = bpy.data.materials.new("clay")
clay.use_nodes = True
bsdf = next(n for n in clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
bsdf.inputs["Base Color"].default_value = (0.75, 0.52, 0.40, 1)
bsdf.inputs["Roughness"].default_value = 0.6


def add(name, data, matrix):
    o = bpy.data.objects.new(name, data)
    o.matrix_world = matrix
    scene.collection.objects.link(o)
    return o


def label(text, x, z, size=0.024, color=ink):
    c = bpy.data.curves.new(text, "FONT")
    c.body, c.size, c.align_x, c.align_y = text, size, "CENTER", "CENTER"
    c.materials.append(color)
    add(text, c, Matrix.Translation((x, 0, z)) @ Euler((math.pi / 2, 0, 0)).to_matrix().to_4x4())


def overlay(view, data, picture):
    x0, y0, x1, y1 = WINDOW[view]
    u = (np.arange((x1 - x0) * ZOOM) + 0.5) / ZOOM + x0 + MIDDLE[view]
    v = (np.arange((y1 - y0) * ZOOM) + 0.5) / ZOOM + y0
    img = picture[np.floor(v).astype(int)[:, None], np.floor(u).astype(int)].copy()
    # Fade the picture so the lines stand out
    img = (img * 0.65 + 255 * 0.35).astype(np.uint8)

    def draw(points, color, size):
        for px, py in points:
            i, j = int((px - x0) * ZOOM), int((py - y0) * ZOOM)
            img[max(j - size, 0):j + size + 1, max(i - size, 0):i + size + 1] = color
    for key, color in ((f"skip_{view}", BLUE), (f"guess_{view}", ORANGE)):
        if key in data:
            draw(data[key][::2], color, 3)
    draw(data[f"edge_{view}"], RED, 2)
    h, w = img.shape[:2]
    image = bpy.data.images.new(view, w, h)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = img[::-1] / 255
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    return emission(view, image=image)


data = np.load(OUT / f"{NAME}_overlay.npz")
picture = subject.picture()
W, H = 0.60, 0.65
for i, view in enumerate(("front", "side")):
    x = 0.32 + i * 0.66
    me = bpy.data.meshes.new(view)
    me.from_pydata([(-W / 2, 0, -H / 2), (W / 2, 0, -H / 2), (W / 2, 0, H / 2), (-W / 2, 0, H / 2)],
                   [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for l, co in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        l.uv = co
    me.materials.append(overlay(view, data, picture))
    add(view, me, Matrix.Translation((x, 0, 0)))
    label(f"{view.capitalize()} over reference", x, H / 2 + 0.03)
KEYX = 1.66
KEY = [("Fitted form", RED), ("Measured, left for stage 3", BLUE), ("Estimated", ORANGE)]
if NAME == "refined":
    KEY = [("After", RED), ("Before", BLUE)]
elif NAME != "skull":
    KEY.pop(1)
for i, (text, color) in enumerate(KEY):
    linear = [(c / 255) ** 2.2 for c in color]
    label(text, KEYX, 0.18 - i * 0.05, 0.028, emission(text, linear))

def project_drawing(mesh, centre):
    """Lay the front view flat onto the face, to judge the form with its eyes."""
    global drawn
    scale, floor = subject.SCALE, subject.FLOOR
    h, w = picture.shape[:2]
    image = bpy.data.images.new("drawing", w, h)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = picture[::-1] / 255
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    uv = mesh.uv_layers.new(name="front")
    edge = data["half_width"]
    edge = edge[edge[:, 1] > 90]
    edge = edge[edge[:, 1].argsort()]
    for face in mesh.polygons:
        # Decide per face: a face split between the two would smear
        x = face.center.x + centre.x
        rows = [floor - (mesh.vertices[i].co.z + centre.z) / scale for i in face.vertices]
        # Off the front of the face, use one plain patch of forehead
        # and stay clear of the drawn outline
        row = sum(rows) / len(rows)
        front = (face.normal.y < -0.1 and 95 < min(rows) and max(rows) < 288
                 and abs(x) / scale < np.interp(row, edge[:, 1], edge[:, 0]) - 10)
        for i in face.loop_indices:
            co = mesh.vertices[mesh.loops[i].vertex_index].co + centre
            uv.data[i].uv = (((MIDDLE["front"] + co.x / scale) / w,
                              1 - (floor - co.z / scale) / h) if front
                             else (303 / w, 1 - 140 / h))
    drawn = bpy.data.materials.new("drawn")
    drawn.use_nodes = True
    nodes = drawn.node_tree.nodes
    t = nodes.new("ShaderNodeTexImage")
    t.image = image
    b = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = 0.8
    drawn.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])


SHOWN = (1.25 / 607) / subject.SCALE      # every head is drawn the same size
bpy.ops.wm.obj_import(filepath=str(OUT / f"{NAME}.obj"))
src = bpy.context.selected_objects[0]
mesh = src.data
mesh.transform(src.matrix_world)
bpy.data.objects.remove(src)
co = [v.co for v in mesh.vertices]
centre = Vector([(min(c[a] for c in co) + max(c[a] for c in co)) / 2 for a in range(3)])
mesh.transform(Matrix.Translation(-centre))
mesh.materials.clear()
mesh.materials.append(clay)
mesh.materials.append(ink)
if NAME != "skull":
    project_drawing(mesh, centre)
# (label, turn, tilt, edges)
VIEWS = [("Front", 0, 0, False), ("Side", 90, 0, False), ("3/4", 40, 12, False),
         ("Below", 25, -45, False), ("3/4 edges", 40, 12, True)]
if NAME == "head":
    VIEWS[3:] = [("Back 3/4", 145, 12, False), ("3/4 with the drawing", 40, 8, None)]
if NAME in ("template", "refined"):
    VIEWS = [("Front", 0, 0, True), ("Side", 90, 0, True), ("3/4", 40, 12, True),
             ("3/4 without edges", 40, 12, False), ("3/4 with the drawing", 40, 8, None)]
for i, (name, turn, tilt, edges) in enumerate(VIEWS):
    x = 0.20 + i * 0.44
    o = add(name, mesh, Matrix.Translation((x, 0, -0.68)) @ Matrix.Scale(SHOWN, 4)
            @ Euler((math.radians(tilt), 0, 0)).to_matrix().to_4x4()
            @ Euler((0, 0, math.radians(turn))).to_matrix().to_4x4())
    if edges is None:
        o.data = mesh.copy()
        o.data.materials[0] = drawn
    elif edges:
        w = o.modifiers.new("edges", "WIREFRAME")
        w.thickness, w.use_replace, w.material_offset, w.offset = 0.0014, False, 1, 0
    label(name, x, -0.41)

for power, rot in ((3.0, (50, 0, -40)), (0.8, (60, 0, 60))):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy, light.angle, light.use_shadow = power, 0.1, False
    add("sun", light, Euler([math.radians(a) for a in rot]).to_matrix().to_4x4())
world = bpy.data.worlds.new("w")
world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.8, 0.85, 0.9, 1), 0.55
scene.world = world
cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", 2.24
scene.camera = add("cam", cam, Matrix.Translation((1.08, -3, -0.27))
                   @ Euler((math.pi / 2, 0, 0)).to_matrix().to_4x4())
scene.render.resolution_x, scene.render.resolution_y = 1900, 1130
scene.view_settings.view_transform = "Standard"
scene.eevee.taa_render_samples = 16
scene.render.filepath = str(OUT / f"{NAME}.png")
bpy.ops.render.render(write_still=True)
