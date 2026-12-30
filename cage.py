"""The faceted ("low-poly adventurer") body: every corner and face, laid by hand.

Corners are pixels of the picture they were read from (styles/low_poly_adventurer.json):
x from the middle, row, column of the side view (facing right). Only the half with
x >= 0 is listed; build() mirrors it. The arm is listed level (T-pose), though the
picture shows it hanging: Cage.limb holds its corners as (distance from the shoulder's
joint along the arm, above the arm's axis, column of the side view).
Faces are loops of names, in either direction: orient() turns them outwards.

A character drawn with hair and clothes on hides too much of the outline to fit this
cage by itself. It has corners of its own, characters/<id>/body/cage.txt, read from its
own picture: the tables below by name ([head], [torso], [leg], [arm] ...). What it does
not list stays as here. See `own`.
"""
import numpy as np

HEAD = """
CR 0 44 668         FC1 0 52 701        F11 23 55 697       S1 29.5 51.6 668    B11 23 54 640       BC1 0 50 635
FC2 0 72.6 720.6    F12 26.5 76 716     F22 41.6 81.6 700   S2 45.7 70 668      B22 42.3 82 629     B12 25 75 616       BC2 0 73.7 611
FC3 0 94.5 725      F13 25 96 721.5     F23 40.7 99 703     S3 50.9 93 666
FC4 0 109 725.4     F14 22 108 721.8    F24 40.5 110 704    B24 41.6 110 625    B14 25 108.5 610    BC4 0 108.6 604
BR0 0 121 723.6     BRs 4.6 121 722     E1 9 116 719.8      E2 23 113.5 717
NT0 0 143.3 733.7   NTs 3.4 143.3 732.6 NW 8.8 146.3 721.5  NB0 0 149.4 724.6
CI 15 140 717.5     CK 36.8 139 706      MC 14 157 714.6     M0 0 158 723
CH 0 180.6 716.6      J2 31.8 161.3 702   J1 35.8 161.8 678
At 48.8 112 667     Af 45 130 671.5     Ab 40.6 147.5 671    Bt 47 116 652       Bb 41 142 654
R1 57.4 114 655     R2 60.3 128.5 650.5 R3 53 141 655       R4 46.7 149 665
H1 53 118.5 661     H2 56 127.5 656.5   H3 49.8 139.5 663   HF 47.5 127 668     HQ 43.5 127.5 661
B25 37.3 136 632    B15 22 138 618      BC5 0 140 615
"""
# The corners of the ear that stand clear of the head
EAR = {"R1", "R2", "R3", "R4", "H1", "H2", "H3", "HF", "HQ"}
HEAD_FACES = """
CR FC1 F11 S1 / CR S1 B11 BC1
FC1 FC2 F12 F11 / F11 F12 F22 / F11 F22 S2 S1 / S1 S2 B22 B11 / B11 B22 B12 / B11 B12 BC2 BC1
FC2 FC3 F13 F12 / F12 F13 F23 F22 / F22 F23 S3 S2 / S2 S3 B22 / B22 B24 B14 B12 / B12 B14 BC4 BC2
FC3 FC4 F14 F13 / F13 F14 F24 F23 / F23 F24 At S3 / S3 At Bt / S3 Bt B24 B22
FC4 BR0 BRs E1 / FC4 E1 F14 / F14 E1 E2 / F14 E2 F24
BR0 NT0 NTs BRs / BRs NTs NW E1 / E1 NW CI / E1 CI E2 / E2 CI CK F24
NT0 NB0 NW NTs / NB0 M0 MC NW / NW MC CI / CI MC CK / CK MC J2 / M0 CH J2 MC
F24 CK Af At / CK Ab Af / CK J2 J1 Ab
At H1 R1 / R1 H1 H2 R2 / R2 H2 H3 R3 / R3 H3 R4 / R4 H3 Ab / At Af HF H1 / Af Ab H3 HF / H1 HQ H2 / H2 HQ H3 / H3 HQ HF / HF HQ H1
At R1 Bt / R1 R2 Bb Bt / R2 R3 Bb / R3 R4 Ab Bb
B24 Bt Bb B25 / B24 B25 B15 B14 / B14 B15 BC5 BC4
J2 CH J1 / CH N1t J1 / CH N0t N1t / J1 N1t N2t / Ab J1 N2t Bb / Bb N2t N3t B25 / B25 N3t B15 / B15 N3t N4t BC5
"""

TORSO = """
N0t 0 177 688       N1t 16 174 682      N2t 26 170.5 662      N3t 15.5 159 643    N4t 0 160.5 638
N0 0 199 683        N1 17 194 680       N2 26 187.5 656     N3 18 186 638       N4 0 187.5 632
F0c 0 219 693       F1c 11.5 211 692    K 50 209 684        TB 52 207 636
U0 0 202 624.5      V1 20 218 616       V2 55 230 618.5     Z1 34 263 614       Z0 0 256 617.5
F0p 0 263 713.5     F1p 12.2 267 717    F3p 49.3 266 706
F1u 12.2 272 714.5  F3u 46.7 277 703
F0r 0 286 716.7     F2r 33 298 713.5    F3r 51 300 698      Sr 61.5 297 664     B3r 48 299 633      B1r 20 297 626.5    B0r 0 297 629
F0w 0 322 715       F2w 29 320 712.5    F3w 46.7 323 697    Sw 54 323 664       B3w 40.6 324 640    B1w 17 322 631      B0w 0 322 633.5
F0n 0 347 714.5     F2n 28 346 712      F3n 46.7 346 697.5  Sn 54.5 346 664     B3n 40.6 345 641.5  B1n 18 345 633.5    B0n 0 345 636
F0s 0 372.5 716     F2s 29 371 713.5    F3s 50 369 699      Ss 59 366 664       B3s 44.5 364 640   B1s 18 363 629      B0s 0 363 631
"""
TORSO_FACES = """
N0t N0 N1 N1t / N1t N1 N2 N2t / N2t N2 N3 N3t / N3t N3 N4 N4t
N0 F0c F1c N1 / N1 F1c K / N1 K N2 / N2 K a2 a3 / N2 a3 a4 TB / N2 TB N3
F0c F0p F1p F1c / F1c F1p F3p K / K F3p a0 a1 / K a1 a2
F0p F0r F2r F1u / F0p F1u F1p / F1p F1u F3u F3p / F3p F3u a7 a0 / F1u F2r F3u / F3u F2r F3r / F3u F3r Sr a7
N3 V1 U0 N4 / N3 TB V2 V1 / TB a4 a5 V2 / V2 a5 a6 / V2 a6 Z1 / V1 V2 Z1 / U0 V1 Z0 / V1 Z1 Z0
Z0 Z1 B1r B0r / Z1 B3r B1r / Z1 a6 B3r / a6 a7 Sr B3r
F0r F0w F2w F2r / F2r F2w F3w F3r / F3r F3w Sw Sr / Sr Sw B3w B3r / B3r B3w B1w B1r / B1r B1w B0w B0r
F0w F0n F2n F2w / F2w F2n F3n F3w / F3w F3n Sn Sw / Sw Sn B3n B3w / B3w B3n B1n B1w / B1w B1n B0n B0w
F0n F0s F2s F2n / F2n F2s F3s F3n / F3n F3s Ss Sn / Sn Ss B3s B3n / B3n B3s B1s B1n / B1n B1s B0s B0n
"""
# Where the arm leaves the chest: front low, front, front top, top, back top, back, back low, armpit
ARMHOLE = """
a0 70 247 682       a1 69 229 690       a2 66.5 212 681     a3 65 203.5 658
a4 68 209.5 637     a5 71 229 627       a6 73 247.6 635     a7 67 262 659
"""

HIPS = """
F0h 0 388 716.5     F2h 29 395 712.5    F3h 55 402 696.5    Sh 65.5 401 663     B3h 51 400 631      B1h 27 395 619.5    B0h 0 394 623
Cf 0 428 703        Gf 30.4 417 712     C0 0 440 670        P 10 439 670        Cb 0 429 640
Gb 30 416 619       G0 0 415 624        Go 56 427 628       Gc 33 436 631
"""
HIPS_FACES = """
F0s F0h F2h F2s / F2s F2h F3h F3s / F3s F3h Sh Ss / Ss Sh B3h B3s / B3s B3h B1h B1s / B1s B1h B0h B0s
F0h Cf Gf F2h / F2h Gf t1 / F2h t1 t2 F3h / F3h t2 t3 Sh / Sh t3 t4 B3h / B3h t4 Go
Cf P Gf / Cf C0 P / Gf P t0 / Gf t0 t1 / P t7 t0
B0h B1h Gb G0 / G0 Gb Gc Cb / B1h B3h Go Gb / Gb Go Gc / Go t4 t5 Gc / Gc t5 t6 / Cb Gc P / Cb P C0 / Gc t6 P / P t6 t7
"""
# Rings of eight down the leg: front inner, front, front outer, outer, back outer, back, back inner, inner
LEG = """
t  18 466 697    43 462.5 706.5   66 460 697    75.4 458.5 666   64 459.5 641    43 461 633     18 466 641    10.6 467 668
u  24 501 692    46 499 702.5     68.6 497 692  75 495 666       66 497 643      45 499 636.5   24 501 645    18.5 502 667
k  35.5 534 687  51 529 693.8     67 531 686    72 533 666       66 534 645      50 535 640     33 534 647    28 534 667
m  41.5 551 687  51 551 693       67 547 685.5  72.8 549 664     67 547 645      52 543 641     37 549 647    32.8 552 665
n  43 565 677    57 569 683.2     70 562 676    78 567 659       71 566 637      55 566 631.5   38 568 637    32 570 658
c  41 592 672    60 590 679.6     76 586 670    83 586 655       74 586 629      56 587 624     38 590 631    31 592 653
s  50 633 665    63.5 635 671     76 633 664.5  79.5 633 651     73 633 635.5    60 634 630.4   48 633 636.5  44 631 651
j  54 668 664    66 668 670       75.5 668 663.5  79 668 651     73 668 638      62 669 632.5   52 668 638    49 668 651
f  56 687 689    71 686 692       83 689 687    84 682 652       75 690 632      62 692 627.5   51 690 632    48 682 652
g  54 704 733    77 703 736       100 705.5 724  95 703.5 684    75 702 629      62 702 625.5   51 702 629    47.5 703.5 684
h  54 717 733    78 717 735.5     102 717 723   97 717 684       75 717 630      62 717 627     51 717 630    47 717 684
"""
# Rings of eight along the level arm, in the armhole's order: distance from the joint,
# above and below the axis, and the columns of the side view (and the distance under the
# arm, where it is another). x0 and x1 make the round of the shoulder with the arm down
ARM = """
x0  2    30    25.5  629   679     9
x1  14   24    23.5  630   677.5   19
x2  30   19.5  23    632   677
x3  40   15.8  24.8  632   676
x4  68   13.8  23.8  632   670
x5  90   12.4  21.3  632   663
x7  115  18    25.5  630   671.5
x8  152  12.3  19.4  643   678
x9  183  7.2   15.8  654   680
"""
# The hand, from the wrist (ring x9): the palm's middle, the row of knuckles, the fingers
PALM = """
x10 206  3.6   18.5  655   697
"""
KNUCKLES = (229, 1.5, 12)                         # along, above and below the axis
WEBS = (705, 693.5, 680.7, 667.8, 655.6)            # columns between the fingers, from the index
FINGERS = (42, 47, 43, 35)                          # lengths
CURL = (20, 42)                                     # degrees each half of a finger points down
THUMB = ((205, -21, 702, 6.6), (213, -30, 710, 6.3), (224, -39.5, 716, 5.2))   # along, up, column, half width
HAND_FACES = """
q1 q2 T0 / q2 T1 T0 / q2 q3 T2 T1 / q3 q4 T3 T2 / q4 T4 T3 / q4 q5 T4 / q5 L4 T4 / q5 q6 L4
q6 L3 L4 / q6 q7 L2 L3 / q7 q0 L1 L2 / q0 L0 L1 / q0 q1 L0 / q1 T0 L0
"""
# The section of an arm in shares of its half height and half depth, in the armhole's order
SECTION = ((-.72, .78), (0, 1), (.72, .78), (1, 0), (.72, -.78), (0, -1), (-.72, -.78), (-1, 0))


def table(text):
    v = text.split()
    if len(set(v[::4])) < len(v) // 4:
        raise ValueError("a corner is listed twice")
    return {v[i]: np.array(v[i + 1:i + 4], float) for i in range(0, len(v), 4)}


def loops(text):
    return [f.split() for f in text.replace("\n", " / ").split("/") if f.strip()]


TABLES = {"head": HEAD, "head_faces": HEAD_FACES, "torso": TORSO, "torso_faces": TORSO_FACES, "armhole": ARMHOLE,
          "hips": HIPS, "hips_faces": HIPS_FACES, "leg": LEG, "arm": ARM, "palm": PALM, "hand_faces": HAND_FACES}
HAND = {"knuckles": KNUCKLES, "webs": WEBS, "fingers": FINGERS, "curl": CURL, "thumb": THUMB}


def own(text):
    """A character's own cage.txt -> (tables by name, the lines of [paint]). [hand] holds
    knuckles, webs, fingers, curl and thumb; a # starts a remark where a space follows it."""
    tables, now = {}, None
    for line in text.splitlines():
        line = line.split("# ")[0].strip()
        if line.startswith("["):
            now = line.strip("[]")
            tables[now] = []
        elif line:
            tables[now].append(line)
    paint = [v.split() for v in tables.pop("paint", [])]
    for key, *v in (line.split() for line in tables.pop("hand", [])):
        v = [float(q) for q in v]
        tables[key] = [v[i:i + 4] for i in range(0, len(v), 4)] if key == "thumb" else v
    unknown = set(tables) - set(TABLES) - set(HAND)
    if unknown:
        raise ValueError(f"unknown tables: {unknown}")
    return {k: "\n".join(v) if k in TABLES else v for k, v in tables.items()}, paint


class Cage:
    """points {name: [x, row, column]}, limb {name: [along, up, column]}, faces
    [names] and the part of every face, for x >= 0."""
    ear, roots = EAR, ("At", "Af", "Ab")        # the ear's corners, and some where it stands on the head
    armpit, top = -20, 32       # how far below and above its axis the arm starts farther in or out than there
    regions = None              # facet.py knows them
    button = ()                 # the corners of a round nose (smooth_face.py)

    def __init__(self, tables={}):
        self.points, self.limb, self.faces, self.parts = {}, {}, [], []
        self.t, self.own = {**TABLES, **HAND, **tables}, tables
        self.points.update(table("\n".join(self.t[n] for n in ("head", "torso", "armhole", "hips"))))
        for part in ("head", "torso", "hips"):
            self.add(loops(self.t[part + "_faces"]), part)
        self.leg()
        self.arm()

    def add(self, faces, part):
        self.faces += faces
        self.parts += [part] * len(faces)

    def rings(self, a, b, part, skip=()):
        self.add([[f"{a}{i}", f"{b}{i}", f"{b}{(i + 1) % 8}", f"{a}{(i + 1) % 8}"] for i in range(8) if i not in skip], part)

    def leg(self):
        names = []
        for line in self.t["leg"].strip().splitlines():
            name, *v = line.split()
            names.append(name)
            for i, p in enumerate(np.array(v, float).reshape(8, 3)):
                self.points[f"{name}{i}"] = p
        for a, b in zip(names, names[1:]):
            self.rings(a, b, "foot" if a in "jfg" else "leg")
        self.add([[f"{names[-1]}{i}" for i in range(8)]], "foot")

    def arm(self):
        before = "a"
        for line in (self.t["arm"] + "\n" + self.t["palm"]).split("\n"):
            if not line.strip():
                continue
            name, *v = line.split()
            along, top, low, back, ahead, under = map(float, v if len(v) > 5 else [*v, v[0]])
            name = {"x10": "q"}.get(name, name + "_")
            for i, (u, w) in enumerate(SECTION):
                self.limb[f"{name}{i}"] = np.array(
                    [along + (under - along) * max(-u, 0), (top - low) / 2 + u * (top + low) / 2, (back + ahead) / 2 + w * (ahead - back) / 2])
            self.rings(before, name, "hand" if name == "q" else "arm", (0, 1) if name == "q" else ())
            before = name
        self.hand()

    def hand(self):
        along, top, low = self.t["knuckles"]
        WEBS, THUMB = self.t["webs"], self.t["thumb"]
        wide = (WEBS[0] - WEBS[-1]) / (HAND["webs"][0] - HAND["webs"][-1])     # finger to finger
        for i, c in enumerate(WEBS):
            self.limb[f"T{i}"], self.limb[f"L{i}"] = np.array([along, top, c]), np.array([along, -low, c])
        self.add(loops(self.t["hand_faces"]), "hand")
        for i, length in enumerate(self.t["fingers"]):
            z = (WEBS[i] + WEBS[i + 1]) / 2 + (1.5 - i) * 0.6 * wide
            at, half = np.array([along, (top - low) / 2]), (WEBS[i] - WEBS[i + 1]) / 2
            root = [f"T{i}", f"T{i + 1}", f"L{i + 1}", f"L{i}"]
            for n, (turn, thick, share) in enumerate(zip(self.t["curl"], (5.9 * wide, 4.6 * wide), (0.86, 0.74))):
                t = np.radians(turn)
                at = at + length / 2 * np.array([np.cos(t), -np.sin(t)])
                lean = np.radians(np.mean(self.t["curl"][n:n + 2]))
                up = np.array([np.sin(lean), np.cos(lean)]) * thick
                ring = [f"G{i}{n}{k}" for k in range(4)]
                for name, u, w in zip(ring, (1, 1, -1, -1), (1, -1, -1, 1)):
                    self.limb[name] = np.array([*(at + u * up), z + w * half * share])
                self.add([[root[k], ring[k], ring[(k + 1) % 4], root[(k + 1) % 4]] for k in range(4)], "hand")
                root = ring
            self.add([root], "hand")
        way = np.array(THUMB[-1][:3]) - THUMB[0][:3]
        way /= np.linalg.norm(way)
        out = np.array([1.0, 0, 0]) - way[0] * way          # to the fingers
        out /= np.linalg.norm(out)
        up = np.cross(out, way)
        up *= np.sign(up[1])
        before = None
        for n, (*at, half) in enumerate(THUMB):
            ring = [f"P{n}{k}" for k in range(4)]
            for name, u, w in zip(ring, (-1, 1, 1, -1), (1, 1, -1, -1)):
                self.limb[name] = np.array(at) + half * (u * out + w * up)
            if n:
                self.add([[before[k], ring[k], ring[(k + 1) % 4], before[(k + 1) % 4]] for k in range(4)], "hand")
            before = ring
        self.add([before], "hand")
        self.add(loops("x9_2 q2 P01 P00 / q2 q1 P01 / q1 q0 P02 P01 / q0 x9_0 P03 P02 / x9_0 x9_1 P03 / x9_1 x9_2 P00 P03"), "hand")


    def split(self, a, b, name, at):
        """A new corner on the edge between a and b: the faces beside it get one more line each."""
        self.points[name] = np.array(at, float)
        for i in range(len(self.faces)):
            f = list(self.faces[i])
            if a in f and b in f and abs(f.index(a) - f.index(b)) in (1, len(f) - 1):
                k = f.index(b) if f[(f.index(a) + 1) % len(f)] == b else f.index(a)
                f = [*f[k:], *f[:k]]                # from one end of the edge round to the other
                self.faces[i] = [name, *f[:2]]
                self.faces.append([name, *f[1:]])
                self.parts.append(self.parts[i])

    def creased(self, corners):
        """The faces round these corners as triangles from there: a line across one of them would bridge the hollow it lies in."""
        faces, parts = [], []
        for f, part in zip(self.faces, self.parts):
            cut = [[f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1)] if f[0] in corners else [f]
            faces += cut
            parts += [part] * len(cut)
        self.faces, self.parts = faces, parts

    def edges(self):
        """Distances along the arm, and how far it reaches above and below its axis there."""
        rings = [[float(q) for q in line.split()[1:]] for line in self.t["arm"].strip().splitlines()]
        stations = np.arange(36, rings[-1][0], 4)
        return stations, np.stack([np.interp(stations, [r[0] for r in rings], [r[i] for r in rings]) for i in (1, 2)], 1)


class Mesh:
    """A finished smooth body (mesh_base.py) in the place of a cage."""
    def __init__(self, kept, joint, wrist):
        """`joint`: the shoulder's (from the middle, row); `wrist`: how far from it that is."""
        self.wrist, n = wrist, len(kept["points"])
        arm = {i for f, part in zip(kept["faces"], kept["parts"]) if part == "arm" for i in f}
        ring = [i for i in range(n) if i < 8 or i in arm]           # the armhole: its eight corners, and those between them
        names = [f"{'a' if i in ring else 'p'}{i}" for i in range(n)] + [f"l{i}" for i in range(len(kept["limb"]))]
        self.points = dict(zip(names, np.array(kept["points"])))
        self.limb = dict(zip(names[n:], np.array(kept["limb"])))
        self.faces, self.parts, self.regions = [[names[i] for i in f] for f in kept["faces"]], kept["parts"], kept["regions"]
        self.button = [names[i] for i in kept.get("button", ())]
        self.ear, self.roots = {names[i] for i in kept["ear"]}, [names[i] for i in kept["roots"]]
        hole = np.array(kept["points"])[ring]
        self.t = {"armhole": " ".join(f"a{i} {x} {y} {c}" for i, (x, y, c) in zip(ring, hole))}
        up = joint[1] - hole[:, 1]
        self.armpit, self.top = .6 * up.min(), 1.25 * up.max()
        self.start = {f"a{i}": (x - joint[0], joint[1] - y, c) for i, (x, y, c) in zip(ring, hole)}

    def edges(self):
        from body import outline_of
        at = {**self.start, **self.limb}
        names = {n: i for i, n in enumerate(at)}
        tris = np.array([[names[f[0]], names[f[i]], names[f[i + 1]]] for f, part in zip(self.faces, self.parts)
                         if part in ("arm", "hand") for i in range(1, len(f) - 1)])
        stations = np.arange(36, self.wrist, 4)
        low, high = outline_of(np.array(list(at.values()), float), tris, 1, 0, stations).T
        return stations, np.stack([high, -low], 1)


def orient(faces, points, same_start=False):
    """Turn every face so that neighbours agree and the closed skin faces outwards.
    same_start: a turned face keeps its first corner, so that bent ones fold alike left and right."""
    back = (lambda f: [f[0], *f[:0:-1]]) if same_start else (lambda f: f[::-1])
    beside = {}
    for i, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            beside.setdefault(frozenset((a, b)), []).append((i, a, b))
    bad = {tuple(sorted(e)): len(v) for e, v in beside.items() if len(v) != 2}
    if bad:
        raise ValueError(f"edges without two faces: {bad}")
    turn, todo = {0: False}, [0]
    while todo:
        i = todo.pop()
        for a, b in zip(faces[i], faces[i][1:] + faces[i][:1]):
            for j, c, d in beside[frozenset((a, b))]:
                if j != i:
                    want = turn[i] ^ ((a, b) == (c, d))
                    if j not in turn:
                        turn[j] = want
                        todo.append(j)
                    elif turn[j] != want:
                        raise ValueError(f"face {faces[j]} cannot agree with its neighbours")
    if len(turn) != len(faces):
        raise ValueError("not one skin")
    out = [back(f) if turn[i] else list(f) for i, f in enumerate(faces)]
    p = np.array(points)
    volume = sum(np.dot(p[f[0]], np.cross(p[f[k]], p[f[k + 1]])) for f in out for k in range(1, len(f) - 1))
    return out if volume > 0 else [back(f) for f in out]


def whole(half, faces, parts, same_start=False):
    """Both halves as one skin, from {name: (x, up, forward)} of the half with x >= 0."""
    names, points, index = [], [], {}
    for sx in (1, -1):
        for n, (x, up, ahead) in half.items():
            if sx < 0 and x == 0:
                index[n, sx] = index[n, 1]
                continue
            index[n, sx] = len(points)
            names.append((n, sx))
            points.append((sx * x, up, ahead))
    return names, np.array(points), orient([[index[n, sx] for n in f] for sx in (1, -1) for f in faces], points, same_start), parts * 2
