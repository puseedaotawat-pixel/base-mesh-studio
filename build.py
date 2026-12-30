"""Stage 1: build the test shapes, export them and check them.

    python build.py [--resolution 20]
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

import checks
import sdf
from mesher import mesh_sdf, write_obj

OUT = Path(__file__).parent / "out"
R = 0.10  # test sphere radius: about the size of a head


def test_shapes():
    return {
        "sphere": sdf.sphere(R),
        "rounded_box": sdf.box(0.20, 0.16, 0.12, radius=0.03),
        "blend": sdf.smooth_union(sdf.sphere(0.075).translate(y=-0.04),
                                  sdf.sphere(0.05).translate(y=0.06), k=0.05),
        # Off-centre on purpose (+X, up, front): it also shows the axes are right
        "dent": sdf.smooth_subtract(sdf.sphere(R),
                                    sdf.sphere(0.035).translate(0.035, 0.02, 0.095),
                                    k=0.03),
    }


def examine(mesh, shape, exact=None):
    """exact: optional function point -> true distance, independent of the SDF."""
    tris = mesh.triangles
    measure = exact or (lambda p: checks.surface_distance(p, shape))
    r = {"triangles": len(tris), **checks.topology(tris),
         **checks.geometry(mesh.vertices, tris, shape)}
    # Vertices sit on the surface; the flat faces between them cut the corners,
    # so the middle of the faces is where the visible error is.
    for key, pts in (("raw", mesh.raw_vertices), ("vertex", mesh.vertices),
                     ("face", mesh.vertices[tris].mean(1))):
        d = measure(pts) * 1000
        r[key + "_max"], r[key + "_avg"] = float(d.max()), float(d.mean())
    r["ok"] = (not any(r[k] for k in ("open_edges", "crowded_edges", "inconsistent_edges",
                                      "pinched_vertices", "inward_faces", "degenerate_faces"))
               and r["parts"] == 1 and r["euler"] == 2 and r["volume"] > 0
               and r["vertex_max"] < 0.01)
    return r


def report(name, r):
    print(f"{name:12} {'PASS' if r['ok'] else 'FAIL'}  tris {r['triangles']:5}  "
          f"open {r['open_edges']} crowded {r['crowded_edges']} "
          f"flipped {r['inconsistent_edges']} pinched {r['pinched_vertices']} "
          f"parts {r['parts']} euler {r['euler']} inward {r['inward_faces']} "
          f"degenerate {r['degenerate_faces']} min-angle {r['min_angle']:.1f}\n"
          f"{'':18}mm max/avg: vertices {r['vertex_max']:.6f}/{r['vertex_avg']:.6f}  "
          f"before projection {r['raw_max']:.3f}/{r['raw_avg']:.3f}  "
          f"face centres {r['face_max']:.3f}/{r['face_avg']:.3f}")


def exact_sphere(p):
    return np.abs(np.sqrt((p * p).sum(1)) - R)


def self_test():
    """Checks are only worth something if they catch a broken mesh."""
    mesh = mesh_sdf(sdf.sphere(R), 12)
    t = mesh.triangles
    hole = checks.topology(t[1:])
    flipped = t.copy()
    flipped[0] = flipped[0, ::-1]
    inside_out = checks.geometry(mesh.vertices, t[:, ::-1], sdf.sphere(R))
    pts = mesh.raw_vertices
    gap = np.abs(checks.surface_distance(pts, sdf.sphere(R)) - exact_sphere(pts)).max()
    results = {
        "missing triangle is found": hole["open_edges"] == 3,
        "flipped triangle is found": checks.topology(flipped)["inconsistent_edges"] == 3,
        "inside-out mesh is found": inside_out["inward_faces"] == len(t)
        and inside_out["volume"] < 0,
        "distance estimate matches the sphere formula": gap < 1e-8,
    }
    # Primitives and transforms the four test shapes do not use
    extra = {
        "ellipsoid": sdf.ellipsoid(0.08, 0.11, 0.09),
        "capsule": sdf.capsule((0, -0.05, 0), (0.03, 0.05, 0.02), 0.03),
        "union": sdf.union(sdf.sphere(0.06), sdf.sphere(0.05).translate(y=0.06)),
        "rotate+scale": sdf.box(0.1, 0.1, 0.1, 0.02).scale(1, 1.5, 0.8).rotate(20, 30, 40),
        "sharp box": sdf.box(0.1, 0.12, 0.14),
    }
    for name, shape in extra.items():
        r = examine(mesh_sdf(shape, 20), shape)
        # Sharp creases leave vertices a little off the surface: topology only
        results[f"{name} is closed, manifold, outward"] = r["ok"] or not any(
            r[k] for k in ("open_edges", "crowded_edges", "inconsistent_edges",
                           "pinched_vertices", "inward_faces", "degenerate_faces"))
    for name, ok in results.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    return all(results.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolution", type=int, default=20,
                    help="cubes along the longest side (default 20)")
    n = ap.parse_args().resolution
    OUT.mkdir(exist_ok=True)

    print("Self-test")
    good = self_test()
    print(f"\nShapes at resolution {n}")
    for name, shape in test_shapes().items():
        mesh = mesh_sdf(shape, n)
        r = examine(mesh, shape, exact_sphere if name == "sphere" else None)
        report(name, r)
        good &= r["ok"]
        write_obj(OUT / f"{name}.obj", mesh, shape, name)

    print("\nSphere: resolution against error (exact formula)")
    volume = 4 / 3 * math.pi * R**3
    for m in (8, 12, 20, 32, 48):
        r = examine(mesh_sdf(sdf.sphere(R), m), sdf.sphere(R), exact_sphere)
        print(f"  {m:3} cubes {r['triangles']:6} tris  face centres max {r['face_max']:.3f} mm  "
              f"volume {100 * (r['volume'] / volume - 1):+.2f}%  {'PASS' if r['ok'] else 'FAIL'}")
        good &= r["ok"]
    print("\nALL PASS" if good else "\nSOMETHING FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
