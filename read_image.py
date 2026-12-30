"""Decode a picture to a numpy file (plain Python here has no image library).

    blender -b --factory-startup -P read_image.py -- in.jpg out.npy
"""
import sys

import bpy
import numpy as np

src, dst = sys.argv[sys.argv.index("--") + 1:]
img = bpy.data.images.load(src)
w, h = img.size
px = np.empty(w * h * 4, np.float32)
img.pixels.foreach_get(px)
# Blender stores the bottom row first
np.save(dst, (px.reshape(h, w, 4)[::-1, :, :3] * 255).round().astype(np.uint8))
