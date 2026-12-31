# Base Mesh Studio

Makes low-poly 3D characters from pictures: a character sheet with the front, the side and (if you have it) the back
goes in, and a base mesh with its own face, hair and clothes comes out.

It runs on your own computer. No AI model, no internet connection and no Blender are needed: every step is plain
Python and numpy, in the scripts of this folder.

## Download for Windows

Get the `.zip` from [Releases](https://github.com/puseedaotawat-pixel/base-mesh-studio/releases), unpack the whole
folder and open `BaseMeshStudio.exe`. No Python is needed. Characters are kept in `BaseMeshStudio Data` beside it.

The program is not signed, so Windows may warn about an unknown publisher the first time. The SHA-256 of the `.zip` is
on its release page, to check that the file is the one that was published there.

## Start from the source code

Needs Python (tested with 3.14, on Windows 11).

```
pip install -r requirements.txt
python studio.py
```

On Windows you can double-click `Base Mesh Studio.bat` instead. `python studio.py --browser` starts only the server and
prints an address to open in a browser; `--home <folder>` keeps characters and results somewhere else.

Then choose a picture, a name and a style, and press Generate. Texts in the program are in English and Thai.

## Pictures that work

- In colour, on a plain background of any one colour that differs from the hair and the clothes.
- The whole figure from the front (both eyes visible) and from the side; the back is optional. All in one picture, or
  one file for each side.
- Arms level or slanting down, nothing cut off by the edge, the figures not touching each other.
- The figure about 450 pixels tall or more.

Use only pictures that you have the right to use.

## Base bodies

A character starts as the bare base body of its style. Six are included, and no sample pictures, characters or other models.

| Style | With hair and clothes on | Bald, in tight clothes, arms level |
|---|---|---|
| Low-poly (man, woman) | works at once | works at once |
| Anime (man, woman) | works at once | works at once |
| Chibi (boy, girl) | works at once | works at once |
| A style of your own | needs a base body that you make first | works at once |

Leave Style at Auto if you are not sure. Clothes do not tell a man's body from a woman's, so Auto takes the woman or the
girl for Anime and Chibi: choose the style yourself for a man or a boy.

The low-poly bodies are part of the code (`cage.py`, `cage_woman.txt`), the others are `mesh_<style>.json`. To make a
base body for another style:

1. Generate a character of that style from a picture of a bald figure in tight clothes with level arms.
2. Run `python mesh_base.py --character <id>`. It writes `mesh_<style>.json`.
3. From then on, pictures with hair and clothes work in that style too.

`life.py` and `realistic.py` do the same from two closed body meshes of your own, `bodies/life_man.glb` and
`bodies/life_woman.glb`. `python ready.py --keep <id> <model>` keeps a finished hair or outfit, so that it is tried on
later pictures. No finished hair or outfit is included. With one that suits the picture the result is better than what
the program makes from the picture alone, most of all for low-poly hair.

## The sculpting guide

[SCULPTING.md](SCULPTING.md) (in Thai) is the method itself: how a character is measured, sculpted by hand and compared
with its picture. The pictures and models it speaks of are not included.

`real.py` and the `real_*.py` files make smooth, scan-like characters from a photograph with three views. They are not part
of the program: they need Blender, and a `characters/<id>/shape.py` with the measures of your character, written by hand.

## How it works

1. `sheet.py` reads the picture: which figure is the front, where the face, the arms and the feet are.
2. `facet.py` moves the style's base body onto it. A bald figure is sculpted from its outline instead: `skull.py`,
   `head.py`, `body.py`, `assemble.py`.
3. `hair_trace.py` and the `hair_*.py` files make the hair.
4. `wear_trace.py` makes the clothes.

Results can be exported from the program as `.glb`, `.obj` or `.lowpoly.json`.

## Pack it as a program

```
pip install pyinstaller
python build_studio.py
```

makes `dist/BaseMeshStudio/BaseMeshStudio.exe`, which needs no Python. If you hand it to others, the GPL asks you to
give them the matching source code too, and what is packed with it has licences of its own: they are in `licenses/`,
which is packed too. Bring the versions in `licenses/THIRD_PARTY.txt` up to date.

## Licence

Copyright (C) 2026 Akira

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, version 3 of the License.

If you pass on this program or a changed version of it, you must do so under the same licence and make the source code
available. It comes without any warranty. The full text is in [LICENSE](LICENSE).

The licence is about the program. The characters you make with it are yours, as far as the pictures are.

Other people's work used here:

- [three.js](https://threejs.org) in `studio/vendor/`: MIT, see `studio/vendor/three-LICENSE.txt`.
- [PySide6 (Qt for Python)](https://doc.qt.io/qtforpython-6/), installed separately: LGPL-3.0 (some parts GPL-3.0).
- [NumPy](https://numpy.org), installed separately: BSD-3-Clause.

What the packed program holds, with links to the source code of Qt: [licenses/THIRD_PARTY.txt](licenses/THIRD_PARTY.txt).
