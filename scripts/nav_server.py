"""SuperSemanticMap 交互式导航页面后端 (标准库 http.server, 零额外依赖).

API:
  GET  /                     → web/nav.html
  GET  /web/*                → 前端静态文件
  GET  /navmap/*             → 地图 bundle (点云 bin / json)
  POST /api/ground {instruction}          → VLM 场景图接地 → 目标序列
  POST /api/plan {start:[x,y], targets:[id...]} → A* 多段路径
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supersemanticmap.navigation import NavMap
from supersemanticmap.vlm import VLMGrounder

CFG = yaml.safe_load(open(ROOT / "config/supersemanticmap.yaml"))
NAVMAP_DIR = ROOT / "outputs/navmap"
WEB = ROOT / "web"

def load_navmap():
    """加载 navmap。尚未建图(目录/占据图不存在)时返回 None 并给出清晰提示,不抛异常;
    仅在地图存在却加载失败时才作为错误报出。清空 outputs 后属正常的"待建图"状态。"""
    if not (NAVMAP_DIR / "occupancy.json").exists():
        print("[navmap 尚未建图] outputs/navmap 为空,请在「增量建图」页建图,完成后自动加载。", flush=True)
        return None
    try:
        return NavMap(str(NAVMAP_DIR))
    except Exception as e:
        print(f"[navmap 加载失败] {e}", flush=True)
        return None


navmap = load_navmap()
grounder = VLMGrounder(CFG)
lock = threading.Lock()

# ---- CRUD: 实例/标牌/区域 增删改查 (管理页面用) ----
FILES = {"inst": "instances.json", "sign": "signs.json"}   # 数组型


def reload_navmap():
    global navmap
    navmap = load_navmap()


def load_items(kind):
    f = NAVMAP_DIR / FILES[kind]
    return json.loads(f.read_text()) if f.exists() else []


def save_items(kind, items):
    (NAVMAP_DIR / FILES[kind]).write_text(json.dumps(items, ensure_ascii=False, indent=1))


# ---- 交互建图: 子进程管理 + 实时快照 ----
PYBIN = sys.executable
LIVE_DIR = ROOT / "outputs/live"
MAPS_ROOT = ROOT / "outputs/maps"
build = {"proc": None, "map_name": None, "log": []}


def build_start(data_path, map_name, regions=True):
    if build["proc"] and build["proc"].poll() is None:
        return {"error": "已有建图任务在运行, 请先停止"}
    dp = Path(data_path).expanduser()
    if not dp.exists():
        return {"error": f"数据路径不存在: {data_path}"}
    map_name = re.sub(r"[^\w一-鿿.-]", "_", map_name or "map")
    import shutil
    if LIVE_DIR.exists():
        shutil.rmtree(LIVE_DIR)
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [PYBIN, str(ROOT / "scripts/build_map.py"), "--bag", str(dp),
           "--map-name", map_name, "--out-root", str(MAPS_ROOT), "--live-dir", str(LIVE_DIR)]
    if regions:
        cmd.append("--regions")
    env = dict(os.environ, HF_HUB_OFFLINE="1", all_proxy="")
    logf = open(LIVE_DIR / "build.log", "w")
    build["proc"] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
    build["map_name"] = map_name
    return {"ok": True, "map_name": map_name}


def build_status():
    p = build["proc"]
    running = bool(p and p.poll() is None)
    st = {"running": running, "map_name": build["map_name"]}
    for f in ("stage.json", "progress.json", "done.json"):
        fp = LIVE_DIR / f
        if fp.exists():
            try:
                st[f.split(".")[0]] = json.loads(fp.read_text())
            except Exception:
                pass
    if not running and p is not None:
        st["exit"] = p.poll()
    if st.get("done") and build.get("applied") != build["map_name"]:
        build["applied"] = build["map_name"]   # 建图完成自动设为当前地图
        reload_navmap()
    return st


def build_stop():
    p = build["proc"]
    if p and p.poll() is None:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            p.terminate()
        return {"ok": True, "stopped": True}
    return {"ok": True, "stopped": False}


# ---- 服务器目录浏览 (建图路径选择, 限 HOME 内防遍历) ----
BROWSE_ROOT = Path.home().resolve()


def browse_dir(d):
    try:
        p = (Path(d) if d else BROWSE_ROOT / "datas").resolve()
        if p != BROWSE_ROOT and BROWSE_ROOT not in p.parents:
            p = BROWSE_ROOT           # 越界(试图出 HOME) → 拉回根
        if not p.is_dir():
            p = BROWSE_ROOT
        dirs = sorted(x.name for x in p.iterdir() if x.is_dir() and not x.name.startswith("."))
    except Exception:
        p = BROWSE_ROOT
        dirs = []
    return {"path": str(p), "parent": (None if p == BROWSE_ROOT else str(p.parent)), "dirs": dirs}


# ---- 地图管理: 列表 / 设为导航地图 / 删除 ----
def list_maps():
    cur = NAVMAP_DIR.resolve().parent.name if NAVMAP_DIR.is_symlink() else None
    maps = []
    for d in sorted(MAPS_ROOT.glob("*")):
        if not d.is_dir():
            continue
        nav = d / "navmap"
        ready = (nav / "occupancy.json").exists()
        ni = ns = 0
        if ready:
            try:
                ni = len(json.loads((nav / "instances.json").read_text()))
                sf = nav / "signs.json"
                ns = len(json.loads(sf.read_text())) if sf.exists() else 0
            except Exception:
                ready = False
        building = bool(build["proc"] and build["proc"].poll() is None and build["map_name"] == d.name)
        maps.append({"name": d.name, "ready": ready, "n_inst": ni, "n_sign": ns,
                     "current": d.name == cur, "building": building})
    return {"maps": maps, "current": cur}


def _safe_map_dir(name):
    """把地图名解析到 MAPS_ROOT 下, 防目录穿越."""
    clean = re.sub(r"[^\w一-鿿.-]", "_", name or "")
    if clean in ("", ".", ".."):
        return None
    d = (MAPS_ROOT / clean).resolve()
    return d if d.parent == MAPS_ROOT.resolve() else None


def activate_map(name):
    d = _safe_map_dir(name)
    if d is None or not d.exists():
        return {"error": "地图不存在"}
    nav = d / "navmap"
    if not (nav / "occupancy.json").exists():
        return {"error": "该地图未建完或无数据, 无法设为导航地图"}
    if NAVMAP_DIR.is_symlink():
        NAVMAP_DIR.unlink()
    elif NAVMAP_DIR.exists():
        shutil.rmtree(NAVMAP_DIR)
    NAVMAP_DIR.symlink_to(nav.resolve(), target_is_directory=True)
    reload_navmap()
    return {"ok": True, "current": d.name}


def delete_map(name):
    d = _safe_map_dir(name)
    if d is None or not d.exists():
        return {"error": "地图不存在"}
    if build["proc"] and build["proc"].poll() is None and build["map_name"] == d.name:
        return {"error": "该地图正在建图, 请先停止后再删除"}
    was_current = NAVMAP_DIR.is_symlink() and NAVMAP_DIR.resolve().parent.name == d.name
    shutil.rmtree(d)   # 含 navmap + depth_cache, 清空该地图所有建图数据
    if was_current and NAVMAP_DIR.is_symlink():
        NAVMAP_DIR.unlink()
        reload_navmap()   # 当前导航地图被删 → 回到"尚未建图"
    return {"ok": True, "was_current": was_current}


def crud(kind, action, iid, fields):
    if kind == "region":
        d = json.loads((NAVMAP_DIR / "regions.json").read_text())
        arr = d["regions"]
    else:
        d = None
        arr = load_items(kind)
    idx = next((i for i, x in enumerate(arr) if x["id"] == iid), None)
    if action == "delete":
        if idx is None:
            return {"error": "id not found"}
        arr.pop(idx)
    elif action == "update":
        if idx is None:
            return {"error": "id not found"}
        arr[idx].update(fields or {})
    else:
        return {"error": "bad action"}
    if kind == "region":
        d["regions"] = arr
        (NAVMAP_DIR / "regions.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))
    else:
        save_items(kind, arr)
    reload_navmap()
    return {"ok": True, "count": len(arr)}

MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript",
        ".json": "application/json", ".bin": "application/octet-stream",
        ".txt": "text/plain; charset=utf-8", ".css": "text/css",
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def safe_under(base: Path, rel: str) -> Path | None:
    """把 rel 解析到 base 下, 防目录穿越; 支持子目录 (inst_crops/x.jpg)."""
    p = (base / rel).resolve()
    return p if base.resolve() in p.parents or p == base.resolve() else None


class H(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, p: Path):
        if not p.is_file():
            return self._send(404, b'{"error":"not found"}')
        self._send(200, p.read_bytes(), MIME.get(p.suffix, "application/octet-stream"))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._file(WEB / "index.html")
        if path == "/nav":
            return self._file(WEB / "nav.html")
        if path.startswith("/web/"):
            name = Path(path[5:]).name  # 防目录穿越
            return self._file(WEB / name)
        if path.startswith("/navmap/"):
            p = safe_under(NAVMAP_DIR, path[8:])
            return self._file(p) if p else self._send(404, b'{"error":"not found"}')
        if path == "/manage":
            return self._file(WEB / "manage.html")
        if path == "/build":
            return self._file(WEB / "build.html")
        if path == "/api/list":
            from urllib.parse import parse_qs, urlparse
            kind = (parse_qs(urlparse(self.path).query).get("type", ["inst"])[0])
            if kind == "region":
                items = json.loads((NAVMAP_DIR / "regions.json").read_text())["regions"]
            else:
                items = load_items(kind)
            return self._send(200, json.dumps(items, ensure_ascii=False).encode())
        if path == "/api/build/status":
            return self._send(200, json.dumps(build_status(), ensure_ascii=False).encode())
        if path == "/api/maps":
            return self._send(200, json.dumps(list_maps(), ensure_ascii=False).encode())
        if path == "/api/browse":
            from urllib.parse import parse_qs, urlparse
            d = parse_qs(urlparse(self.path).query).get("path", [""])[0]
            return self._send(200, json.dumps(browse_dir(d), ensure_ascii=False).encode())
        if path.startswith("/live/"):
            p = safe_under(LIVE_DIR, path[6:])
            return self._file(p) if p else self._send(404, b'{"error":"not found"}')
        return self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, b'{"error":"bad json"}')

        if self.path in ("/api/ground", "/api/plan") and navmap is None:
            return self._send(409, json.dumps(
                {"error": "尚未建图,请先在「增量建图」页建图后再导航"}, ensure_ascii=False).encode())

        if self.path == "/api/ground":
            instruction = (req.get("instruction") or "").strip()
            if not instruction:
                return self._send(400, b'{"error":"empty instruction"}')
            try:
                with lock:  # vLLM 单并发即可
                    out = grounder.query(navmap.scene_graph_text, instruction, timeout=180)
            except Exception as e:  # vLLM 不可达等
                return self._send(502, json.dumps({"error": f"VLM failed: {e}"}).encode())
            targets = []
            for name in out.get("answer_ids", []):
                m = re.search(r"_(\d+)$", name)
                if not m:
                    continue
                inst = navmap.instances.get(int(m.group(1)))
                if inst:
                    targets.append({"id": inst["id"], "name": inst["name"],
                                    "label": inst["label"], "centroid": inst["centroid"],
                                    "status": inst["status"], "text": inst.get("text")})
            body = {"targets": targets, "raw": out["raw"]}
            return self._send(200, json.dumps(body, ensure_ascii=False).encode())

        if self.path == "/api/plan":
            start = req.get("start") or navmap.robot["end_pos"][:2]
            ids = [int(t) for t in req.get("targets", [])]
            legs = navmap.plan_route(start[:2], ids)
            return self._send(200, json.dumps({"legs": legs}).encode())

        if self.path == "/api/edit":
            try:
                with lock:
                    res = crud(req["type"], req["action"], req["id"], req.get("fields"))
                return self._send(200, json.dumps(res, ensure_ascii=False).encode())
            except Exception as e:
                return self._send(500, json.dumps({"error": str(e)}).encode())

        if self.path == "/api/build/start":
            res = build_start(req.get("data_path", ""), req.get("map_name", ""), req.get("regions", True))
            return self._send(200, json.dumps(res, ensure_ascii=False).encode())
        if self.path == "/api/build/stop":
            return self._send(200, json.dumps(build_stop()).encode())
        if self.path == "/api/maps/activate":
            with lock:
                return self._send(200, json.dumps(activate_map(req.get("name", "")), ensure_ascii=False).encode())
        if self.path == "/api/maps/delete":
            with lock:
                return self._send(200, json.dumps(delete_map(req.get("name", "")), ensure_ascii=False).encode())

        return self._send(404, b'{"error":"not found"}')

    def log_message(self, fmt, *args):
        pass  # 安静


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9091
    print(f"SuperSemanticMap nav server 就绪 → 浏览器访问 http://127.0.0.1:{port}/  "
          f"(navmap: {NAVMAP_DIR})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
