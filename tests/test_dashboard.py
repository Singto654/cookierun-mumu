"""Web dashboard API + review popup + readouts ported from the user's shared build."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import pytest

from crbot import coords, web
from crbot.notify import Notifier
from crbot.readout import item_stock

FIX = Path(__file__).parent / "fixtures"


def test_review_popup_is_handled_everywhere():
    assert cv2.imread(str(Path(web.ROOT) / "templates" / "REVIEW_1.png")) is not None
    assert "REVIEW" in coords.DETECTION_GROUPS["PRE_GAME"]
    assert "REVIEW" in coords.DETECTION_GROUPS["POST_GAME"]


def test_stock_ocr_on_real_purchase_screens():
    stock = cv2.imread(str(FIX / "purchase_stock.png"))
    assert item_stock(stock, "fast_start") == 3 and item_stock(stock, "cookie_relay") == 7
    assert item_stock(cv2.imread(str(FIX / "purchase_tiles_checked.png")), "cookie_relay") == 4


def test_notifier_is_off_and_masks_url():
    n = Notifier("https://discord.com/api/webhooks/123456789/abcdefghijklmnopqrstuvwxyz")
    assert n.send("round", "x") is False                      # disabled -> nothing sent
    pub = n.public()
    assert pub["webhook_set"] and "abcdefghijklmnop" not in pub["webhook_hint"]
    assert not Notifier("https://example.com/hook").valid_url()


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "WEB_SETTINGS", tmp_path / "web_settings.json")
    monkeypatch.setattr(web, "ROOT", str(tmp_path))            # test log lines stay out of logs/
    hub = web.Hub()
    hub.frame = lambda: None                                   # no emulator in tests
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(hub, None))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", hub
    httpd.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.read()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_status_and_settings_roundtrip(server):
    base, hub = server
    code, page = _get(base + "/")
    assert code == 200 and "CookieRun Bot".encode() in page
    assert json.loads(_get(base + "/api/status")[1])["busy"] is False
    assert _post(base + "/api/settings", {"features": {"max_runs": 7}})[0] == 200
    assert json.loads(_get(base + "/api/settings")[1])["raw"]["features"]["max_runs"] == 7
    assert _post(base + "/api/settings", {"learn": {"device": "intel"}})[0] == 400
    hub.log("hello")
    assert any(x["line"].endswith("hello") for x in json.loads(_get(base + "/api/logs?since=0")[1]))


def test_stream_sends_jpeg_parts(server):
    import numpy as np
    base, hub = server
    frames = iter(np.full((720, 1280, 3), v, np.uint8) for v in range(10_000))
    hub.frame = lambda max_age=0.4: next(frames)
    r = urllib.request.urlopen(base + "/api/stream.mjpg?fps=30", timeout=5)
    assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    chunk = r.read(60_000)
    r.close()
    assert chunk.count(b"--frame") >= 2 and b"\xff\xd8" in chunk      # several JPEG parts


def test_stream_keepalive_without_frames(server):
    """MuMu closed: the stream still writes a blank line every 2 s, so a thread whose viewer
    left hits a write error and ends instead of looping forever."""
    base, hub = server
    hub.frame = lambda max_age=0.4: None
    r = urllib.request.urlopen(base + "/api/stream.mjpg?fps=30", timeout=5)
    assert r.read(2) == b"\r\n"
    r.close()


def test_port_is_exclusive():
    """Windows let a 2nd copy (SO_REUSEADDR) listen on the same port, so requests reached the
    oldest copy (no stream route -> black live view). The dashboard now binds exclusively."""
    a = web.DashboardServer(("127.0.0.1", 0), web.make_handler(web.Hub(), None))
    port = a.server_address[1]
    try:
        with pytest.raises(OSError):
            web.DashboardServer(("127.0.0.1", port), web.make_handler(web.Hub(), None))
        with pytest.raises(OSError):
            ThreadingHTTPServer(("127.0.0.1", port), web.make_handler(web.Hub(), None))
    finally:
        a.server_close()


def test_status_reports_build_and_stale(server, monkeypatch):
    import os
    base, hub = server
    s = json.loads(_get(base + "/api/status")[1])
    assert s["build"] == web.BUILD and s["pid"] == os.getpid() and s["can_quit"] is False
    monkeypatch.setattr(web, "code_build", lambda: "changed")
    hub._stale = (0.0, False)
    assert json.loads(_get(base + "/api/status")[1])["stale"] is True


def test_cross_origin_post_is_refused(server):
    base, _ = server
    body = json.dumps({"features": {"max_runs": 3}}).encode()

    def post(origin):
        req = urllib.request.Request(base + "/api/settings", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Origin": origin})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code
    assert post("https://evil.example") == 403
    assert post("null") == 403
    assert post(base) == 200                                    # the dashboard page itself


def test_shutdown_and_restart_endpoints(server):
    base, hub = server
    assert _post(base + "/api/shutdown", {})[0] == 400          # not started via serve()
    calls = []
    done = threading.Event()
    hub.quit = lambda restart: (calls.append(restart), done.set())
    assert _post(base + "/api/restart", {})[0] == 200
    assert done.wait(3) and calls == [True]
    done.clear()
    assert _post(base + "/api/shutdown", {})[0] == 200
    assert done.wait(3) and calls == [True, False]


def _serve_in_thread(port):
    t = threading.Thread(target=web.serve, kwargs={"port": port, "open_browser": False}, daemon=True)
    t.start()
    return t


def _wait(cond, secs=10.0):
    import time
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_second_start_opens_the_running_copy(server, monkeypatch):
    """Same code already running on the port: serve() returns at once instead of a 2nd server."""
    monkeypatch.setattr(web.Hub, "frame", lambda self, max_age=0.4: None)
    base, _ = server
    port = int(base.rsplit(":", 1)[1])
    # the fixture's server is a plain ThreadingHTTPServer; serve() must not bind next to it
    assert web.serve(port=port, open_browser=False) is None


def test_running_copy_on_a_higher_port_is_reused(tmp_path, monkeypatch):
    """A copy on 8766 (8765 was taken earlier, now free): start again must open that copy,
    not bind 8765 as a second dashboard."""
    monkeypatch.setattr(web, "ROOT", str(tmp_path))
    monkeypatch.setattr(web.Hub, "frame", lambda self, max_age=0.4: None)
    srv = web.DashboardServer(("127.0.0.1", 0), web.make_handler(web.Hub(), None))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert web.serve(port=srv.server_address[1] - 1, open_browser=False) is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_relaunch_args_keep_the_port():
    assert web.relaunch_args([], 8766) == ["--port", "8766", "--no-browser"]
    assert web.relaunch_args(["--config", "a.yaml", "--port", "8765", "--no-browser"], 8767) == \
        ["--config", "a.yaml", "--port", "8767", "--no-browser"]
    assert web.relaunch_args(["--port=9000", "--host", "0.0.0.0"], 9000) == \
        ["--host", "0.0.0.0", "--port", "9000", "--no-browser"]


def test_idle_old_copy_is_replaced(tmp_path, monkeypatch):
    """An idle copy running older code is asked to quit; the new copy takes the same port."""
    monkeypatch.setattr(web, "ROOT", str(tmp_path))
    monkeypatch.setattr(web.Hub, "frame", lambda self, max_age=0.4: None)
    old_hub = web.Hub()
    old = web.DashboardServer(("127.0.0.1", 0), web.make_handler(old_hub, None))
    port = old.server_address[1]
    real_status = old_hub.status
    old_hub.status = lambda: {**real_status(), "build": "older"}
    old_hub.quit = lambda restart: (old.shutdown(), old.server_close())
    threading.Thread(target=old.serve_forever, daemon=True).start()

    t = _serve_in_thread(port)
    assert _wait(lambda: (web._probe(port) or {}).get("build") == web.BUILD)
    assert _post(f"http://127.0.0.1:{port}/api/shutdown", {})[0] == 200
    t.join(25)
    assert not t.is_alive()


def test_token_required_off_localhost():
    hub = web.Hub()
    hub.frame = lambda: None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(hub, "secret"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    with pytest.raises(urllib.error.HTTPError):
        _get(base + "/api/status")
    assert _get(base + "/api/status?token=secret")[0] == 200
    httpd.shutdown()
