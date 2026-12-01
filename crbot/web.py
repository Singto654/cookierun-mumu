"""Web dashboard (replaces the Tk window as the main way to run the bot).

Standard library only. Listens on 127.0.0.1 by default; `--host 0.0.0.0` (phone on the same
Wi-Fi) requires the access token printed at start-up on every API call.
  GET  /                     dashboard page
  GET  /api/status           bot state, metrics, round history, current screen stage
  GET  /api/logs?since=N     log lines after N
  GET  /api/screen.jpg       live screen (MuMu IPC / adb), read-only
  GET  /api/settings         merged settings (config.yaml + web_settings.json)
  POST /api/settings         save overrides  {section: {key: value}}
  POST /api/start | /api/stop
  POST /api/tool/<name>      check | screenshot | bg_test | gpu_info | ai_watch | record | train_model
  GET  /api/learn            recorded runs + model report
  GET/POST /api/discord, POST /api/discord/test
  POST /api/shutdown | /api/restart   quit (or relaunch) this dashboard process

Only one dashboard per port: the port is bound exclusively (Windows would otherwise let a second
copy share it silently and requests would land on whichever copy is oldest). Starting again while
a copy runs opens that copy instead; an idle copy running older code is asked to quit first.
"""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from .settings import DEFAULT_CONFIG, ROOT, SettingsError, build_settings, load_raw, _deep_merge
from .sysutil import TimestampLog

WEB_SETTINGS = Path(ROOT) / "web_settings.json"
PAGE = Path(__file__).resolve().parent / "web" / "index.html"
TOOLS = ("check", "screenshot", "bg_test", "gpu_info", "ai_watch", "record", "train_model")
STOPPABLE = ("record", "train_model", "ai_watch", "bg_test")
CODE_DIR = Path(__file__).resolve().parent


def code_build() -> str:
    """Fingerprint of the Python code on disk. The page is re-read on every request, Python code
    only at start-up, so a running copy whose fingerprint differs from the disk is out of date."""
    h = hashlib.sha1()
    for f in sorted(CODE_DIR.rglob("*.py")) + [Path(ROOT) / "main.py"]:
        try:
            st = f.stat()
        except OSError:
            continue
        h.update(f"{f.name}|{st.st_mtime_ns}|{st.st_size};".encode())
    return h.hexdigest()[:10]


BUILD = code_build()


class DashboardServer(ThreadingHTTPServer):
    """Exclusive bind. The stdlib default (SO_REUSEADDR) lets several copies listen on the same
    Windows port at once, so a fresh start never noticed the port was taken."""
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Hub:
    """Shared state between the HTTP threads, the bot thread and tool threads."""
    def __init__(self, config_path=DEFAULT_CONFIG):
        self.config_path = config_path
        self.lines: deque = deque(maxlen=3000)
        self.seq = 0
        self.lock = threading.Lock()
        self.log = TimestampLog(self._sink, str(Path(ROOT) / "logs"))
        self.bot = None
        self.worker = None
        self.tool_stop = threading.Event()
        self.task = None
        self._ipc = None
        self._last_frame = None
        self._last_stage = None
        self._frame_t = 0.0
        self._frame_lock = threading.Lock()
        self.quit = None                 # set by serve(): quit(restart: bool)
        self.restart = False
        self._stale = (0.0, False)

    def stale(self) -> bool:
        """True when the code on disk changed after this process started (checked every 3 s)."""
        t, v = self._stale
        if time.monotonic() - t >= 3.0:
            v = code_build() != BUILD
            self._stale = (time.monotonic(), v)
        return v

    def _sink(self, line: str) -> None:
        with self.lock:
            self.seq += 1
            self.lines.append((self.seq, line))

    def logs_since(self, n: int) -> list:
        with self.lock:
            return [{"n": i, "line": s} for i, s in self.lines if i > n]

    # ------------------------------------------------------------ settings
    def overrides(self) -> dict:
        try:
            return json.loads(WEB_SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def raw_settings(self) -> dict:
        return _deep_merge(load_raw(self.config_path), self.overrides())

    def settings(self):
        return build_settings(self.raw_settings())

    def save_overrides(self, patch: dict) -> dict:
        merged = _deep_merge(self.overrides(), patch)
        build_settings(_deep_merge(load_raw(self.config_path), merged))   # validate first
        WEB_SETTINGS.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        return merged

    # ------------------------------------------------------------ run control
    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def start(self) -> str:
        if self.busy():
            return "กำลังทำงานอยู่แล้ว"
        from .bot import Bot
        self.bot = Bot(self.settings(), log=self.log)
        self.task = "bot"
        self.worker = threading.Thread(target=self.bot.run, daemon=True)
        self.worker.start()
        return "เริ่มบอทแล้ว"

    def stop(self) -> str:
        self.tool_stop.set()
        if self.bot is not None:
            self.bot.stop()
        return "กำลังหยุด…"

    def run_tool(self, name: str) -> str:
        if name not in TOOLS:
            raise ValueError(f"unknown tool {name}")
        if self.busy():
            return "มีงานอื่นทำอยู่ — หยุดก่อน"
        settings = self.settings()
        self.tool_stop.clear()
        self.task = name

        def job():
            from . import tools
            try:
                fn = getattr(tools, name)
                if name in STOPPABLE:
                    fn(settings, log=self.log, should_stop=self.tool_stop.is_set)
                else:
                    fn(settings, log=self.log)
            except Exception as exc:
                self.log(f"❌ {name}: {type(exc).__name__}: {exc}")
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()
        return f"เริ่ม {name}"

    # ------------------------------------------------------------ live screen
    def frame(self, max_age: float = 0.4):
        """Latest screen (reused for `max_age` s). Running bot's device, else a read-only IPC.
        HTTP threads (status poll, stream, stills) call this at once: one capture at a time, and
        only one thread may open or close the IPC connection."""
        with self._frame_lock:
            return self._frame(max_age)

    def _frame(self, max_age: float):
        now = time.monotonic()
        if self._last_frame is not None and now - self._frame_t < max_age:
            return self._last_frame
        f = None
        bot = self.bot
        if bot is not None and bot.state.get("running") and getattr(bot, "dev", None) is not None:
            try:
                f = bot.dev.frame()
            except Exception:
                f = None
        if f is None:
            try:
                # (re)connect at most every 5 s: MuMu restarts drop the IPC session and the DLL
                # then prints "cannot find rpc connection" on every call
                if not self._ipc and now - getattr(self, "_ipc_try", 0.0) >= 5.0:
                    self._ipc_try = now
                    from .mumu_ipc import MuMuIpc
                    ipc = MuMuIpc(self.settings().device.mumu_index, log=lambda *_: None)
                    self._ipc = ipc if ipc.connect() else None
                    self._ipc_fail = 0
                if self._ipc:
                    raw = self._ipc.capture()
                    if raw is not None:
                        self._ipc_fail = 0
                        f = cv2.resize(raw, (1280, 720)) if raw.shape[1] != 1280 else raw
                    else:
                        self._ipc_fail = getattr(self, "_ipc_fail", 0) + 1
                        if self._ipc_fail >= 3:
                            self._ipc.close()
                            self._ipc = None
            except Exception:
                f = None
        if f is not None:
            self._last_frame, self._frame_t = f, now
        return f

    def stage(self, frame) -> str | None:
        if frame is None:
            return None
        try:
            from .detection import Detector
            if not hasattr(self, "_det"):
                self._det = Detector()
            return self._det.detect_stage(frame)
        except Exception:
            return None

    def status(self) -> dict:
        b = self.bot
        f = self.frame()
        out = {"task": self.task if self.busy() else None, "busy": self.busy(),
               "screen_stage": self.stage(f), "screen_ok": f is not None, "log_seq": self.seq,
               "build": BUILD, "stale": self.stale(), "pid": os.getpid(),
               "can_quit": self.quit is not None}
        if b is not None:
            out["bot"] = b.status()
        return out


def make_handler(hub: Hub, token: str | None):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _auth(self) -> bool:
            if not token:
                return True
            q = parse_qs(urlparse(self.path).query)
            return self.headers.get("X-Token") == token or q.get("token", [""])[0] == token

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _stream(self, fps: float) -> None:
            """MJPEG live view: one long response, a new JPEG part per fresh frame. MuMu IPC
            capture is ~2 ms, so the limit is the encoder (~5 ms) and the fps cap."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            gap = 1.0 / fps
            last = None
            wrote = time.monotonic()
            try:
                while True:
                    t0 = time.monotonic()
                    f = hub.frame(max_age=gap * 0.5)
                    if f is not None and f is not last:          # never resend the same frame
                        last = f
                        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok:
                            data = buf.tobytes()
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                            self.wfile.flush()
                            wrote = t0
                    elif t0 - wrote >= 2.0:
                        # no frames (MuMu closed): a blank line between parts is harmless, and the
                        # write fails once the viewer left, which ends this thread
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        wrote = t0
                    time.sleep(max(0.0, gap - (time.monotonic() - t0)))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return                                           # viewer closed the page

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("body too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if not self._auth():
                return self._json({"error": "token"}, 401)
            try:
                if u.path == "/api/status":
                    return self._json(hub.status())
                if u.path == "/api/logs":
                    since = int(parse_qs(u.query).get("since", ["0"])[0])
                    return self._json(hub.logs_since(since))
                if u.path == "/api/stream.mjpg":
                    fps = min(60.0, max(1.0, float(parse_qs(u.query).get("fps", ["30"])[0])))
                    return self._stream(fps)
                if u.path == "/api/screen.jpg":
                    f = hub.frame()
                    if f is None:
                        return self._send(204, b"", "image/jpeg")
                    ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    return self._send(200, buf.tobytes(), "image/jpeg")
                if u.path == "/api/settings":
                    return self._json({"raw": hub.raw_settings(), "overrides": hub.overrides()})
                if u.path == "/api/learn":
                    from .learn import META_PATH, MODEL_DIR, RUNS_DIR
                    from .learn.dataset import list_runs
                    rep = MODEL_DIR / "train_report.json"
                    return self._json({
                        "runs": list_runs(RUNS_DIR),
                        "report": json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else None,
                        "model": json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else None})
                if u.path == "/api/discord":
                    from .notify import Notifier
                    return self._json(Notifier.load().public())
                return self._json({"error": "not found"}, 404)
            except Exception as exc:
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def _same_origin(self) -> bool:
            """Other websites open in the same browser must not be able to POST here
            (start the bot, change settings, quit). Browsers always send Origin on such posts."""
            o = self.headers.get("Origin")
            return o is None or urlparse(o).netloc == self.headers.get("Host", "")

        def do_POST(self):
            u = urlparse(self.path)
            if not self._auth():
                return self._json({"error": "token"}, 401)
            if not self._same_origin():
                return self._json({"error": "origin"}, 403)
            try:
                if u.path in ("/api/shutdown", "/api/restart"):
                    if hub.quit is None:
                        return self._json({"error": "เปิดผ่าน start.bat เท่านั้นถึงสั่งได้"}, 400)
                    restart = u.path.endswith("restart")
                    threading.Thread(target=hub.quit, args=(restart,), daemon=True).start()
                    return self._json({"msg": "กำลังรีสตาร์ทโปรแกรม…" if restart else "กำลังปิดโปรแกรม…",
                                       "pid": os.getpid()})
                if u.path == "/api/start":
                    return self._json({"msg": hub.start()})
                if u.path == "/api/stop":
                    return self._json({"msg": hub.stop()})
                if u.path == "/api/settings":
                    return self._json({"msg": "บันทึกแล้ว", "overrides": hub.save_overrides(self._body())})
                if u.path == "/api/settings/reset":
                    WEB_SETTINGS.unlink(missing_ok=True)
                    return self._json({"msg": "กลับไปใช้ config.yaml แล้ว"})
                if u.path.startswith("/api/tool/"):
                    return self._json({"msg": hub.run_tool(u.path.rsplit("/", 1)[1])})
                if u.path in ("/api/discord", "/api/discord/test"):
                    from .notify import Notifier
                    n = Notifier.load()
                    if u.path == "/api/discord":
                        b = self._body()
                        if b.get("webhook_url") is not None:
                            n.webhook_url = str(b["webhook_url"]).strip()
                        n.enabled = bool(b.get("enabled", n.enabled))
                        n.notify.update({k: bool(v) for k, v in (b.get("notify") or {}).items()})
                        if n.webhook_url and not n.valid_url():
                            return self._json({"error": "URL ต้องขึ้นต้นด้วย https://discord.com/api/webhooks/"}, 400)
                        n.save()
                        return self._json({"msg": "บันทึกแล้ว", **n.public()})
                    ok = n.send("status", "ทดสอบการแจ้งเตือนจาก CookieRun Bot", log=hub.log, force=True)
                    return self._json({"msg": "ส่งแล้ว" if ok else "ยังไม่ได้ตั้ง webhook ที่ถูกต้อง"})
                return self._json({"error": "not found"}, 404)
            except SettingsError as exc:
                return self._json({"error": str(exc)}, 400)
            except Exception as exc:
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
    return H


def _probe(port: int) -> dict | None:
    """Status of a dashboard already listening on `port`; None = nothing there or not ours."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=4) as r:
            d = json.loads(r.read())
    except Exception:
        return None
    return d if isinstance(d, dict) and "busy" in d and "log_seq" in d else None


def _ask_quit(port: int) -> bool:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/shutdown", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=4) as r:
            return r.status == 200
    except Exception:
        return False


def _bind(host: str, port: int, handler, wait_s: float = 0.0):
    end = time.monotonic() + wait_s
    while True:
        try:
            return DashboardServer((host, port), handler)
        except OSError:
            if time.monotonic() >= end:
                return None
            time.sleep(0.3)


def _show_existing(port: int, why: str, open_browser: bool) -> None:
    url = f"http://127.0.0.1:{port}/"
    print(f"Web Dashboard {why}: {url}")
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    return None


def relaunch_args(argv: list[str], port: int) -> list[str]:
    """Arguments for the restarted copy: same as now, but on the same port and no new tab."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a == "--port":
            skip = True
        elif not (a.startswith("--port=") or a == "--no-browser"):
            out.append(a)
    return out + ["--port", str(port), "--no-browser"]


def _relaunch(port: int) -> None:
    """Start a fresh copy once this one released the port (the open page reloads onto it)."""
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([sys.executable, str(Path(ROOT) / "main.py"), *relaunch_args(sys.argv[1:], port)],
                     cwd=str(ROOT), creationflags=flags, close_fds=True)


def serve(config_path=DEFAULT_CONFIG, host: str = "127.0.0.1", port: int = 8765,
          open_browser: bool = True):
    token = None if host in ("127.0.0.1", "localhost") else secrets.token_urlsafe(12)
    hub = Hub(config_path)
    handler = make_handler(hub, token)
    ports = range(port, port + 20)
    running = []                                         # dashboards already listening: (port, status)
    for q in ports:
        s = _bind(host, q, handler)                      # instant test; refused connects take ~2 s on Windows
        if s is not None:
            s.server_close()
            continue
        st = _probe(q)
        if st is not None:
            running.append((q, st))
    for q, st in running:                                # this version already runs: show it
        if st.get("build") == BUILD:
            return _show_existing(q, "เปิดอยู่แล้ว", open_browser)
    httpd = p = None
    for q, st in running:                                # an idle copy on older code: take its place
        if st.get("can_quit") and not st.get("busy") and _ask_quit(q):
            httpd = _bind(host, q, handler, wait_s=25.0)
            if httpd is not None:
                p = q
                hub.log(f"♻️ ปิดตัวเก่า (pid {st.get('pid')}) แล้วเปิดตัวใหม่แทน")
                break
    if httpd is None:
        for q, st in running:                            # an older copy that is busy: its page offers restart
            if "build" in st and st.get("busy"):
                return _show_existing(q, "ตัวเก่ากำลังทำงาน — กดรีสตาร์ทในหน้าเว็บ", open_browser)
        # copies from before this check existed cannot be asked to quit: take the first free port
        for q in ports:
            httpd = _bind(host, q, handler)
            if httpd is not None:
                p = q
                break
        else:
            raise OSError("หาพอร์ตว่างไม่ได้")
    url = f"http://127.0.0.1:{p}/" + (f"?token={token}" if token else "")
    hub.log(f"🌐 Web Dashboard: {url}  (pid {os.getpid()})")
    print(f"Web Dashboard: {url}" + (f"  (เปิดจากมือถือ: http://<IP เครื่องนี้>:{p}/?token={token})" if token else ""))

    def quit_(restart: bool) -> None:
        hub.log("🔄 รีสตาร์ทโปรแกรม…" if restart else "⏻ ปิดโปรแกรม…")
        hub.stop()
        w = hub.worker
        if w is not None and w.is_alive():
            w.join(timeout=20)
        hub.restart = restart
        httpd.shutdown()
    hub.quit = quit_
    if open_browser:
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop()
        httpd.server_close()
        if hub._ipc:
            try:
                hub._ipc.close()
            except Exception:
                pass
    if hub.restart:
        _relaunch(p)
    return hub
