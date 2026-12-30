"""Local web page for marking points on a character's pictures.

    python mark.py [--port 5192]      then open http://127.0.0.1:5192

Reads and writes only characters/ and styles/. Listens on this computer only.
"""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import character

WEB = character.HERE / "web"
ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,40}")
KINDS = {".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg",
         ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8"}
LIMIT = 40 * 1024 * 1024


class Refused(Exception):
    pass


def image_kind(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    raise Refused("ใช้ได้เฉพาะภาพ PNG, JPG หรือ WebP")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf8")
    part.replace(path)   # never leaves a half written file


def valid(data):
    """The parts the other scripts rely on."""
    try:
        assert 0.1 <= float(data["height"]) <= 10
        for v in ("front", "side"):
            float(data["views"][v]["zero"])
        for key, p in data["points"].items():
            assert key in {s["key"] for s in character.POINTS}
            for xy in p.values():
                assert len(xy) == 2 and all(isinstance(n, (int, float)) for n in xy)
    except (AssertionError, KeyError, TypeError, ValueError, AttributeError):
        raise Refused("ข้อมูลตัวละครไม่ถูกรูปแบบ") from None


VIEWS = ("front", "side", "back")
LINES = ("bang", "side", "wisp", "tail", "lock", "tie", "hairline", "cap")


def valid_hair(data):
    """A hairstyle's lines (web/hair.js): points [x, y] or [x, y, width] per view."""
    number = lambda n: isinstance(n, (int, float)) and not isinstance(n, bool) and abs(n) < 1e5
    try:
        for v in VIEWS:
            assert len(data["views"][v]["box"]) == 4 and all(map(number, data["views"][v]["box"]))
            assert all(len(p) == 2 and all(map(number, p)) for p in data["views"][v]["anchors"].values())
        assert len({q["id"] for q in data["lines"]}) == len(data["lines"])
        for q in data["lines"]:
            assert q["kind"] in LINES and isinstance(q["name"], str) and any(v in q for v in VIEWS)
            size = 2 if q["kind"] in ("hairline", "cap") else 3
            for v in VIEWS:
                assert v not in q or len(q[v]) > 1 and all(len(p) == size and all(map(number, p)) for p in q[v])
    except (AssertionError, KeyError, TypeError, AttributeError):
        raise Refused("ข้อมูลเส้นผมไม่ถูกรูปแบบ") from None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Other web sites must not reach this server through the browser."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def handle_safely(self, work):
        try:
            if not self.local():
                return self.send(403, {"error": "local only"})
            work([unquote(p) for p in urlparse(self.path).path.strip("/").split("/")])
        except Refused as e:
            self.send(400, {"error": str(e)})
        except FileNotFoundError:
            self.send(404, {"error": "ไม่พบไฟล์"})

    def do_GET(self):
        self.handle_safely(self.get)

    def do_POST(self):
        self.handle_safely(self.post)

    def file(self, folder, name):
        path = (folder / name).resolve()
        if path.parent != folder.resolve() or path.suffix not in KINDS:
            raise FileNotFoundError
        self.send(200, path.read_bytes(), KINDS[path.suffix])

    def get(self, path):
        if path == [""]:
            self.file(WEB, "index.html")
        elif path == ["api", "all"]:
            read = lambda f: json.loads(f.read_text("utf8"))
            self.send(200, {
                "points": character.POINTS,
                "characters": {f.parent.name: read(f) for f in sorted(character.CHARACTERS.glob("*/character.json"))},
                "styles": {f.stem: read(f) for f in sorted(character.STYLES.glob("*.json"))}})
        elif path[0] == "image" and len(path) == 3 and ID.fullmatch(path[1]):
            self.file(character.CHARACTERS / path[1], path[2])
        elif path[0] == "image" and len(path) == 5 and path[2] == "hair" and ID.fullmatch(path[1]) and ID.fullmatch(path[3]):
            self.file(character.CHARACTERS / path[1] / "hair" / path[3], path[4])
        elif path[:2] == ["api", "hair"] and len(path) == 3:
            folder = self.folder(path[2])
            self.send(200, {"character": json.loads((folder / "character.json").read_text("utf8")),
                            "hair": {f.parent.name: json.loads(f.read_text("utf8")) for f in sorted(folder.glob("hair/*/marks.json"))}})
        elif len(path) == 1:
            self.file(WEB, path[0])
        else:
            raise FileNotFoundError

    def post(self, path):
        # A custom header cannot be sent across sites without permission
        if self.headers.get("X-Sculpt") != "1":
            raise Refused("missing header")
        size = int(self.headers.get("Content-Length", 0))
        if size > LIMIT:
            raise Refused("ไฟล์ใหญ่เกิน 40 MB")
        body = self.rfile.read(size)
        if path[0] != "api" or len(path) < 2:
            raise FileNotFoundError
        if path[1] == "image" and len(path) == 4 and path[3] in (*VIEWS, "image"):
            folder = self.folder(path[2])
            if (folder / "character.json").exists():
                raise Refused("มีตัวละครชื่อนี้แล้ว")
            name = path[3] + image_kind(body)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(body)
            return self.send(200, {"file": name})
        try:
            data = json.loads(body)
        except ValueError:
            raise Refused("broken JSON") from None
        if path[1] == "hair" and len(path) == 4:
            file = self.folder(path[2]) / "hair" / path[3] / "marks.json"
            if not ID.fullmatch(path[3]) or not file.exists():
                raise Refused("ไม่พบทรงผมนี้")
            valid_hair(data)
            write_json(file, data)
            return self.send(200, {"ok": True})
        valid(data)
        if path[1] == "check":
            self.send(200, {"check": character.check(data), "proportions": character.proportions(data)})
        elif path[1] == "character" and len(path) == 3:
            write_json(self.folder(path[2]) / "character.json", data)
            self.send(200, {"ok": True})
        elif path[1] == "style" and len(path) == 3:
            self.folder(path[2])
            data["proportions"] = character.proportions(data)
            # Built the way the style of the character it was taken from is, on the same body
            for key in ("build", "body"):
                data.pop(key, None)
            file = character.CHARACTERS / str(data.get("from")) / "character.json"
            source = character.load(data["from"]) if ID.fullmatch(str(data.get("from"))) and file.exists() else {}
            file = character.STYLES / f"{source.get('style')}.json"
            if file.exists():
                own = json.loads(file.read_text("utf8"))
                for key, value in (("build", own.get("build")), ("body", character.base(source["style"], own))):
                    if value:
                        data[key] = value
            write_json(character.STYLES / f"{path[2]}.json", data)
            self.send(200, data)
        else:
            raise FileNotFoundError

    @staticmethod
    def folder(name):
        if not ID.fullmatch(name):
            raise Refused("ชื่อไฟล์ใช้ได้เฉพาะ a-z 0-9 _ -")
        return character.CHARACTERS / name


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--port", type=int, default=5192)
    port = args.parse_args().port
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"http://127.0.0.1:{port}", flush=True)
    server.serve_forever()
