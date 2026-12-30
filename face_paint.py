"""A face drawn from shapes measured in the picture (characters/<id>/body/face.txt).

For eyes with colours and light in them, where facet.py's own reading (dark on skin)
is not enough. Pixels are the picture's: column, row. One shape per line, painted in order:
  middle <column>                       the face's middle
  shape <colour> <x row> ...            a smooth closed outline
  poly <colour> <x row> ...             straight edges
  ellipse <colour> <x row> <rx ry>
  glow <colour> <x row> <rx ry>         an ellipse that fades out to its edge: blush, soft shade
A second word after the colour: `to <colour> <row> <row>` fades down to another colour,
`soft <share>` is see-through. `in` before the kind keeps it inside the last shape that
was painted without `in`. `one` before it: only as listed; everything else is on both sides.
"""
from PySide6.QtCore import QBuffer, QIODevice, QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QLinearGradient, QPainter, QPainterPath, QRadialGradient, QTransform

WIDE = 1024
EDGE = 2            # pixels of the picture left clear round it


def outline(kind, v):
    path, p = QPainterPath(), [QPointF(v[i], v[i + 1]) for i in range(0, len(v), 2)]
    if kind in ("ellipse", "glow"):
        path.addEllipse(p[0], p[1].x(), p[1].y())
        return path
    path.moveTo(p[0])
    n = len(p)
    for i in range(n):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        if kind == "poly":
            path.lineTo(c)
        else:
            path.cubicTo(b + (c - a) / 6, c - (d - b) / 6, c)
    path.closeSubpath()
    return path


def read(text):
    middle, shapes, last = 0.0, [], None
    for line in text.splitlines():
        v = line.split("# ")[0].split()
        if not v:
            continue
        if v[0] == "middle":
            middle = float(v[1])
            continue
        inside, one = v[0] == "in", False
        v = v[inside:]
        if v[0] == "one":
            one, v = True, v[1:]
        kind, color, v = v[0], QColor(v[1]), v[2:]
        fill = color
        if v[0] == "to":
            fill = QLinearGradient(0, float(v[2]), 0, float(v[3]))
            fill.setColorAt(0, color)
            fill.setColorAt(1, QColor(v[1]))
            v = v[4:]
        elif v[0] == "soft":
            color.setAlphaF(float(v[1]))
            v = v[2:]
        v = [float(q) for q in v]
        path = outline(kind, v)
        if kind == "glow":
            fade = QRadialGradient(0, 0, 1)
            for t in (0, 0.25, 0.5, 0.75, 1):
                c = QColor(color)
                c.setAlphaF(color.alphaF() * (1 - t * t) ** 2)
                fade.setColorAt(t, c)
            fill = QBrush(fade)
            fill.setTransform(QTransform(v[2], 0, 0, v[3], v[0], v[1]))
        if not inside:
            last = path
        shapes.append((path, fill, last if inside else None, one))
    return middle, shapes


def image(text, zero, limit=None):
    """The PNG, its middle (x from the figure's middle, row) and its size, in pixels of the picture. `limit`: nothing is painted farther from the middle."""
    middle, shapes = read(text)
    box = [q[0].boundingRect() for q in shapes]
    half = max(max(abs(b.left() - middle), abs(b.right() - middle)) for b in box) + EDGE
    half = min(half, limit or half)
    top, bottom = min(b.top() for b in box) - EDGE, max(b.bottom() for b in box) + EDGE
    k = WIDE / (2 * half)
    picture = QImage(WIDE, round((bottom - top) * k), QImage.Format.Format_ARGB32_Premultiplied)
    picture.fill(Qt.GlobalColor.transparent)
    q = QPainter(picture)
    q.setRenderHint(QPainter.RenderHint.Antialiasing)
    q.setPen(Qt.PenStyle.NoPen)
    for path, fill, inside, one in shapes:
        for side in (1,) if one else (1, -1):
            q.resetTransform()
            q.setClipping(False)
            if limit:
                q.setClipRect(EDGE + 1, 0, WIDE - 2 * EDGE - 2, picture.height())       # (what lies beyond the picture has the colour of its edge)
            q.translate(WIDE / 2, 0)
            q.scale(k * side, k)
            q.translate(-middle, -top)
            if inside is not None:
                q.setClipPath(inside, Qt.ClipOperation.IntersectClip if limit else Qt.ClipOperation.ReplaceClip)
            q.fillPath(path, fill)
    q.end()
    data = QBuffer()
    data.open(QIODevice.OpenModeFlag.WriteOnly)
    picture.convertToFormat(QImage.Format.Format_ARGB32).save(data, "PNG")
    return bytes(data.data()), (0.0, (top + bottom) / 2), (2 * half, bottom - top)
