"""One-window controller (idea from cookierun-classic's agents/controller.py, rebuilt for
the merged bot): options, Start/Stop, connection check, screenshot, live stats and log."""
from __future__ import annotations
import json
import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from . import coords
from .bot import Bot
from .settings import ROOT, SettingsError, load_raw, load_settings

STATE_FILE = ROOT / "gui_last.json"
NO_BOOST = "(ไม่ซื้อ)"
TILE_LABEL = {"leave": "ไม่แตะ", "on": "ติ๊ก", "off": "ไม่ติ๊ก"}
TILE_VALUE = {v: k for k, v in TILE_LABEL.items()}
BUY_LABEL = {"auto": "ซื้อเมื่อหมด", "always": "ซื้อทุกรอบ", "never": "ไม่ซื้อ"}
BUY_VALUE = {v: k for k, v in BUY_LABEL.items()}


def _buy_label(value) -> str:
    if isinstance(value, bool):                     # old gui_last.json stored true/false
        return BUY_LABEL["always" if value else "never"]
    return BUY_LABEL.get(str(value), str(value) if str(value) in BUY_VALUE else BUY_LABEL["auto"])
MAX_LOG_LINES = 2000


class App:
    def __init__(self, root: tk.Tk, config_path=None):
        self.root = root
        self.config_path = config_path
        self.q: queue.Queue = queue.Queue()
        self.bot: Bot | None = None
        self.worker: threading.Thread | None = None
        root.title("CookieRun Classic Bot — MuMuPlayer")
        root.geometry("860x900")
        root.minsize(640, 560)

        self.tool_stop = threading.Event()
        raw = self._load_defaults()
        d, f, h = raw.get("device", {}), raw.get("features", {}), raw.get("humanize", {})
        c = raw.get("cards", {})
        lr = raw.get("learn", {})
        self.v = {
            "adb_path": tk.StringVar(value=str(d.get("adb_path") or "")),
            "serial": tk.StringVar(value=str(d.get("serial") or "")),
            "mumu_index": tk.IntVar(value=int(d.get("mumu_index") or 0)),
            "fast_start": tk.BooleanVar(value=bool(f.get("fast_start", False))),
            "cookie_relay": tk.BooleanVar(value=bool(f.get("cookie_relay", False))),
            "fast_start_buy": tk.StringVar(value=_buy_label(f.get("fast_start_buy", "auto"))),
            "cookie_relay_buy": tk.StringVar(value=_buy_label(f.get("cookie_relay_buy", "auto"))),
            "desired_boost": tk.StringVar(value=str(f.get("desired_boost") or "") or NO_BOOST),
            "relic": tk.BooleanVar(value=bool(f.get("relic", True))),
            "lives": tk.BooleanVar(value=bool(f.get("lives", True))),
            "session_reset": tk.BooleanVar(value=bool(f.get("session_reset", True))),
            "ai_play": tk.BooleanVar(value=bool(f.get("ai_play", False))),
            "auto_solve": tk.BooleanVar(value=bool(c.get("auto_solve", True))),
            "policy": tk.StringVar(value=str(lr.get("policy") or "auto")),
            "device_choice": tk.StringVar(value=str(lr.get("device") or "auto")),
            "delay_min_s": tk.DoubleVar(value=float(h.get("delay_min_s", 1.0))),
            "delay_max_s": tk.DoubleVar(value=float(h.get("delay_max_s", 2.0))),
            "max_runs": tk.IntVar(value=int(f.get("max_runs") or 0)),
            "wait_min": tk.DoubleVar(value=float((f.get("wait_between_games_s") or [30, 60])[0])),
            "wait_max": tk.DoubleVar(value=float((f.get("wait_between_games_s") or [30, 60])[1])),
        }
        tiles = f.get("boost_tiles") or {}
        for n in coords.BOOST_TILES:
            state = tiles.get(n, "leave")
            if isinstance(state, bool):
                state = "on" if state else "off"
            self.v[f"tile:{n}"] = tk.StringVar(value=TILE_LABEL.get(str(state).lower(), TILE_LABEL["leave"]))
        self._build()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.after(150, self._drain)

    # ------------------------------------------------------------------ state
    def _load_defaults(self) -> dict:
        try:
            raw = load_raw(self.config_path)
        except SettingsError as exc:
            messagebox.showerror("config.yaml", str(exc))
            raw = {}
        try:
            last = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            last = {}
        raw.setdefault("device", {}).update(
            {k: last[k] for k in ("adb_path", "serial", "mumu_index") if k in last})
        feats = raw.setdefault("features", {})
        feats.update({k: last[k] for k in ("fast_start", "cookie_relay", "fast_start_buy",
                                           "cookie_relay_buy", "desired_boost", "relic",
                                           "lives", "session_reset", "ai_play", "max_runs") if k in last})
        if "wait_min" in last and "wait_max" in last:
            feats["wait_between_games_s"] = [last["wait_min"], last["wait_max"]]
        tiles = dict(feats.get("boost_tiles") or {})
        for n in coords.BOOST_TILES:
            if f"tile:{n}" in last:
                tiles[n] = TILE_VALUE.get(last[f"tile:{n}"], "leave")
        feats["boost_tiles"] = tiles
        raw.setdefault("humanize", {}).update(
            {k: last[k] for k in ("delay_min_s", "delay_max_s") if k in last})
        raw.setdefault("cards", {}).update({k: last[k] for k in ("auto_solve",) if k in last})
        learn = raw.setdefault("learn", {})
        if "policy" in last:
            learn["policy"] = last["policy"]
        if "device_choice" in last:
            learn["device"] = last["device_choice"]
        return raw

    def _values(self) -> dict:
        out = {}
        for k, var in self.v.items():
            try:
                out[k] = var.get()
            except tk.TclError as exc:
                raise SettingsError(f"ช่อง {k} ไม่ถูกต้อง") from exc
        if out["desired_boost"] == NO_BOOST:
            out["desired_boost"] = ""
        return out

    def _overrides(self, vals: dict) -> dict:
        return {
            "device": {"adb_path": vals["adb_path"], "serial": vals["serial"],
                       "mumu_index": vals["mumu_index"]},
            "features": {**{k: vals[k] for k in ("fast_start", "cookie_relay", "desired_boost",
                                                  "relic", "lives", "session_reset", "ai_play",
                                                  "max_runs")},
                         "fast_start_buy": BUY_VALUE.get(vals["fast_start_buy"], "auto"),
                         "cookie_relay_buy": BUY_VALUE.get(vals["cookie_relay_buy"], "auto"),
                         "wait_between_games_s": [vals["wait_min"], vals["wait_max"]],
                         "boost_tiles": {n: TILE_VALUE.get(vals[f"tile:{n}"], "leave")
                                         for n in coords.BOOST_TILES}},
            "humanize": {"delay_min_s": vals["delay_min_s"], "delay_max_s": vals["delay_max_s"]},
            "cards": {"auto_solve": vals["auto_solve"]},
            "learn": {"policy": vals["policy"], "device": vals["device_choice"]},
        }

    def _settings(self):
        vals = self._values()
        settings = load_settings(self.config_path, self._overrides(vals))
        try:
            STATE_FILE.write_text(json.dumps(vals, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
        return settings

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        pad = {"padx": 6, "pady": 3}
        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)

        dev = ttk.LabelFrame(top, text="MuMuPlayer")
        dev.pack(side="left", fill="both", expand=True, **pad)
        ttk.Label(dev, text="ADB serial (ว่าง = หาเอง)").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(dev, textvariable=self.v["serial"], width=20).grid(row=0, column=1, **pad)
        ttk.Label(dev, text="อินสแตนซ์").grid(row=1, column=0, sticky="w", **pad)
        ttk.Spinbox(dev, from_=0, to=31, textvariable=self.v["mumu_index"], width=6).grid(
            row=1, column=1, sticky="w", **pad)
        ttk.Label(dev, text="หน่วงหลังกด (วิ)").grid(row=2, column=0, sticky="w", **pad)
        rng = ttk.Frame(dev)
        rng.grid(row=2, column=1, sticky="w", **pad)
        ttk.Spinbox(rng, from_=1.0, to=10.0, increment=0.1, textvariable=self.v["delay_min_s"],
                    width=5).pack(side="left")
        ttk.Label(rng, text=" ถึง ").pack(side="left")
        ttk.Spinbox(rng, from_=1.5, to=15.0, increment=0.1, textvariable=self.v["delay_max_s"],
                    width=5).pack(side="left")
        ttk.Label(dev, text="จำนวนรอบ (0 = ไม่จำกัด)").grid(row=3, column=0, sticky="w", **pad)
        ttk.Spinbox(dev, from_=0, to=100000, textvariable=self.v["max_runs"], width=8).grid(
            row=3, column=1, sticky="w", **pad)
        ttk.Label(dev, text="พักระหว่างเกม (วิ)").grid(row=5, column=0, sticky="w", **pad)
        wait_row = ttk.Frame(dev)
        wait_row.grid(row=5, column=1, sticky="w", **pad)
        ttk.Spinbox(wait_row, from_=1.0, to=3600.0, increment=1.0, textvariable=self.v["wait_min"],
                    width=6).pack(side="left")
        ttk.Label(wait_row, text=" ถึง ").pack(side="left")
        ttk.Spinbox(wait_row, from_=1.5, to=3600.0, increment=1.0, textvariable=self.v["wait_max"],
                    width=6).pack(side="left")
        tiles = ttk.LabelFrame(dev, text="ช่องบูสต์ (Buy some Boosts!)")
        tiles.grid(row=6, column=0, columnspan=2, sticky="we", **pad)
        for i, n in enumerate(coords.BOOST_TILES):
            ttk.Label(tiles, text=coords.BOOST_TILE_LABELS[n]).grid(row=i, column=0, sticky="w", padx=4)
            ttk.Combobox(tiles, textvariable=self.v[f"tile:{n}"], state="readonly", width=8,
                         values=list(TILE_LABEL.values())).grid(row=i, column=1, sticky="w", padx=4, pady=1)
        ttk.Label(dev, text="ADB path (ว่าง = หาเอง)").grid(row=4, column=0, sticky="w", **pad)
        adb_row = ttk.Frame(dev)
        adb_row.grid(row=4, column=1, sticky="w", **pad)
        ttk.Entry(adb_row, textvariable=self.v["adb_path"], width=14).pack(side="left")
        ttk.Button(adb_row, text="หาเอง", width=6, command=self.auto_adb).pack(side="left", padx=2)

        feat = ttk.LabelFrame(top, text="ฟีเจอร์")
        feat.pack(side="left", fill="both", expand=True, **pad)
        checks = (("fast_start", "ใช้ Fast Start"), ("cookie_relay", "ใช้ Cookie Relay"),
                  ("relic", "เปิด/รับ Relic"), ("lives", "รับ/ส่งหัวใจ"),
                  ("session_reset", "รีสตาร์ทเกมเป็นรอบ 1.5–3 ชม."),
                  ("ai_play", "AI กระโดด/สไลด์ (ทดลอง)"),
                  ("auto_solve", "แก้หน้า Find the jumping card อัตโนมัติ"))
        for i, (k, label) in enumerate(checks):
            ttk.Checkbutton(feat, text=label, variable=self.v[k]).grid(row=i, column=0, sticky="w", **pad)
        ttk.Label(feat, text="Random Boost").grid(row=len(checks), column=0, sticky="w", **pad)
        ttk.Combobox(feat, textvariable=self.v["desired_boost"], state="readonly", width=24,
                     values=[NO_BOOST, coords.ANY_BOOST] + list(coords.BOOSTS)).grid(
            row=len(checks) + 1, column=0, sticky="w", **pad)
        buy = ttk.Frame(feat)
        buy.grid(row=len(checks) + 2, column=0, sticky="w", **pad)
        for i, (k, label) in enumerate((("fast_start_buy", "ซื้อ Fast Start (1,600)"),
                                        ("cookie_relay_buy", "ซื้อ Cookie Relay (3,000)"))):
            ttk.Label(buy, text=label).grid(row=i, column=0, sticky="w")
            ttk.Combobox(buy, textvariable=self.v[k], state="readonly", width=11,
                         values=list(BUY_LABEL.values())).grid(row=i, column=1, sticky="w", padx=4)

        ai = ttk.LabelFrame(self.root, text="AI กระโดด/สไลด์ที่เรียนรู้เอง")
        ai.pack(fill="x", **pad)
        ttk.Label(ai, text="แบบ AI").pack(side="left", **pad)
        ttk.Combobox(ai, textvariable=self.v["policy"], state="readonly", width=8,
                     values=["auto", "rule", "learned"]).pack(side="left", **pad)
        ttk.Label(ai, text="เทรน/รันด้วย").pack(side="left", **pad)
        ttk.Combobox(ai, textvariable=self.v["device_choice"], state="readonly", width=8,
                     values=["auto", "cpu", "nvidia", "amd"]).pack(side="left", **pad)
        self.btn_rec = ttk.Button(ai, text="บันทึกการเล่น (เล่นเอง)", command=self.record)
        self.btn_rec.pack(side="left", **pad)
        self.btn_train = ttk.Button(ai, text="เทรน AI", command=self.train)
        self.btn_train.pack(side="left", **pad)
        self.btn_gpu = ttk.Button(ai, text="ดู GPU", command=self.gpu_info)
        self.btn_gpu.pack(side="left", **pad)

        bar = ttk.Frame(self.root)
        bar.pack(fill="x", **pad)
        self.btn_start = ttk.Button(bar, text="▶ เริ่ม", command=self.start)
        self.btn_start.pack(side="left", **pad)
        self.btn_stop = ttk.Button(bar, text="■ หยุด", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", **pad)
        self.btn_check = ttk.Button(bar, text="ทดสอบเชื่อมต่อ", command=self.check)
        self.btn_check.pack(side="left", **pad)
        self.btn_shot = ttk.Button(bar, text="ถ่ายภาพจอ", command=self.screenshot)
        self.btn_shot.pack(side="left", **pad)
        self.btn_ai = ttk.Button(bar, text="ตรวจ AI 20 วิ (ไม่กด)", command=self.ai_watch)
        self.btn_ai.pack(side="left", **pad)

        self.stats = tk.StringVar(value="ยังไม่เริ่ม")
        ttk.Label(self.root, textvariable=self.stats).pack(fill="x", **pad)
        self.text = ScrolledText(self.root, height=24, wrap="word", state="disabled")
        self.text.pack(fill="both", expand=True, **pad)

    # ------------------------------------------------------------------ actions
    def _busy(self, busy: bool, running: bool = False) -> None:
        state = "disabled" if busy else "normal"
        for b in (self.btn_start, self.btn_check, self.btn_shot, self.btn_ai,
                  self.btn_rec, self.btn_train, self.btn_gpu):
            b.configure(state=state)
        self.btn_stop.configure(state="normal" if running else "disabled")

    def _spawn(self, target, running: bool = False) -> None:
        self._busy(True, running)
        self.worker = threading.Thread(target=target, daemon=True)
        self.worker.start()

    def start(self) -> None:
        try:
            settings = self._settings()
        except SettingsError as exc:
            messagebox.showerror("ตั้งค่าไม่ถูกต้อง", str(exc))
            return
        self.bot = Bot(settings, log=self.q.put,
                       on_stats=lambda m: self.q.put(("stats", m.summary())))
        self.stats.set("กำลังทำงาน…")
        self._spawn(self.bot.run, running=True)

    def stop(self) -> None:
        self.q.put("⏹️ กำลังหยุด… (รอให้คำสั่งที่ค้างอยู่จบ)")
        self.tool_stop.set()
        if self.bot is not None:
            self.bot.stop()

    def _tool(self, name: str, stoppable: bool = False) -> None:
        try:
            settings = self._settings()
        except SettingsError as exc:
            messagebox.showerror("ตั้งค่าไม่ถูกต้อง", str(exc))
            return
        self.tool_stop.clear()

        def job():
            from . import tools
            try:
                fn = getattr(tools, name)
                if stoppable:
                    fn(settings, log=self.q.put, should_stop=self.tool_stop.is_set)
                else:
                    fn(settings, log=self.q.put)
            except Exception as exc:
                self.q.put(f"❌ {type(exc).__name__}: {exc}")
        self._spawn(job, running=stoppable)

    def record(self) -> None:
        self._tool("record", stoppable=True)

    def train(self) -> None:
        self._tool("train_model", stoppable=True)

    def gpu_info(self) -> None:
        self._tool("gpu_info")

    def check(self) -> None:
        self._tool("check")

    def screenshot(self) -> None:
        self._tool("screenshot")

    def ai_watch(self) -> None:
        self._tool("ai_watch")

    def auto_adb(self) -> None:
        from .mumu import find_adb
        try:
            self.v["adb_path"].set(find_adb(""))
        except FileNotFoundError as exc:
            messagebox.showerror("ADB", str(exc))

    # ------------------------------------------------------------------ log pump
    def _append(self, line: str) -> None:
        self.text.configure(state="normal")
        self.text.insert("end", line + "\n")
        extra = int(self.text.index("end-1c").split(".")[0]) - MAX_LOG_LINES
        if extra > 0:
            self.text.delete("1.0", f"{extra + 1}.0")
        self.text.see("end")
        self.text.configure(state="disabled")

    def _drain(self) -> None:
        try:
            while True:
                item = self.q.get_nowait()
                if isinstance(item, tuple) and item and item[0] == "stats":
                    self.stats.set(item[1])
                else:
                    self._append(str(item))
        except queue.Empty:
            pass
        if self.worker is not None and not self.worker.is_alive():
            self.worker = None
            self._busy(False)
        self.root.after(150, self._drain)

    def _on_close(self) -> None:
        if self.bot is not None:
            self.bot.stop()
        if self.worker is not None:
            self.worker.join(timeout=3)
        self.root.destroy()


def run_gui(config_path=None) -> None:
    root = tk.Tk()
    App(root, config_path)
    root.mainloop()
