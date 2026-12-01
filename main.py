"""CookieRun Classic bot for MuMuPlayer.

  python main.py                 เปิดหน้าต่างควบคุม (GUI)
  python main.py --cli           รันในคอนโซล ใช้ค่าจาก config.yaml (Ctrl+C เพื่อหยุด)
  python main.py --cli --ask     รันในคอนโซล แต่ถามตัวเลือกก่อนเริ่ม (แบบบอทเดิม)
  python main.py --check         ทดสอบเชื่อมต่อ + บอกว่าตอนนี้อยู่หน้าจอไหน (ไม่กด)
  python main.py --screenshot    บันทึกภาพจอ + ภาพที่วาดกรอบปุ่มไว้ (ไม่กด)
  python main.py --ai-watch 30   ดูว่า AI จะกระโดด/สไลด์ตอนไหน 30 วิ (ไม่กด)
  python main.py --overlay       ป้าย JUMP/SLIDE ลอยบนจอสำหรับเล่นเอง (ไม่กด)
  python main.py --sandbox       ทดสอบ AI แบบออฟไลน์ ไม่ต้องเปิด MuMu
  python main.py --record        บันทึกตอนคุณเล่นเอง (Space = กระโดด, Shift = สไลด์) เป็นข้อมูลสอน AI
  python main.py --train 20      เทรน AI จากข้อมูลที่บันทึกไว้ 20 รอบ (epoch)
  python main.py --gpu-info      ดูว่าเครื่องนี้เทรนด้วย NVIDIA / AMD / CPU ได้แบบไหน
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crbot import coords  # noqa: E402
from crbot.settings import DEFAULT_CONFIG, SettingsError, load_settings  # noqa: E402


def _console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _yes(prompt: str, ask=input) -> bool:
    return ask(prompt).strip().lower() in {"y", "yes", "ใช่"}


def ask_options(ask=input, out=print) -> dict:
    """Startup questions of cookierun-classic-bot (prompt_user_options) -> config overrides."""
    out("⚙️ --- ตัวเลือกบอท ---")
    fast_start = _yes("⚡ ซื้อ + ใช้ Fast Start? [y/n]: ", ask)
    cookie_relay = _yes("🍪 ซื้อ + ใช้ Cookie Relay? [y/n]: ", ask)
    boost = ""
    if _yes("🎲 ซื้อ Random Boost? [y/n]: ", ask):
        choices = [coords.ANY_BOOST, *coords.BOOSTS]
        out("  เลือกบูสต์ (ต้องตรงกับที่ตั้ง Multi-Buy ในเกม, 1 = ได้อะไรก็เอา):")
        for i, name in enumerate(choices, 1):
            out(f"  {i:2}. {name}")
        while True:
            choice = ask("  ใส่หมายเลข: ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(choices):
                boost = choices[int(choice) - 1]
                out(f"  ✅ เลือก: {boost}")
                break
            out(f"  ⚠️ ใส่เลข 1 ถึง {len(choices)}")
    relic = _yes("🏺 เปิด/รับ Relic? [y/n]: ", ask)
    out("---------------------")
    return {"features": {"fast_start": fast_start, "cookie_relay": cookie_relay,
                         "desired_boost": boost, "relic": relic}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="CookieRun Classic bot for MuMuPlayer")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="path ของ config.yaml")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cli", action="store_true", help="รันในคอนโซล")
    mode.add_argument("--check", action="store_true", help="ทดสอบเชื่อมต่อ (ไม่กด)")
    mode.add_argument("--screenshot", action="store_true", help="บันทึกภาพจอ (ไม่กด)")
    mode.add_argument("--ai-watch", nargs="?", type=float, const=20.0, metavar="SEC",
                      help="ดูการตัดสินใจของ AI (ไม่กด) 0 = ไม่จำกัดเวลา")
    mode.add_argument("--overlay", action="store_true", help="ป้าย JUMP/SLIDE ลอยบนจอ (ไม่กด)")
    mode.add_argument("--sandbox", nargs="*", metavar="EVENT", help="ทดสอบ AI ออฟไลน์")
    mode.add_argument("--record", action="store_true", help="บันทึกตอนคุณเล่นเอง")
    mode.add_argument("--train", nargs="?", type=int, const=0, metavar="EPOCHS", help="เทรน AI")
    mode.add_argument("--gpu-info", action="store_true", help="ดูอุปกรณ์ที่ใช้เทรนได้")
    mode.add_argument("--bg-test", nargs="?", type=float, const=10.0, metavar="SEC",
                      help="ทดสอบว่า MuMu ทำงานเบื้องหลังได้ไหม (ไม่กด)")
    p.add_argument("--device", choices=["auto", "cpu", "nvidia", "amd"],
                   help="เลือกอุปกรณ์เทรน/รัน AI (ทับค่าใน config)")
    mode.add_argument("--gui", action="store_true", help="หน้าต่างควบคุมแบบเดิม (Tk)")
    p.add_argument("--host", default="127.0.0.1", help="Web Dashboard host (0.0.0.0 = เปิดจากมือถือ ต้องใช้ token)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--ask", action="store_true", help="ถามตัวเลือกก่อนเริ่ม (ใช้กับ --cli)")
    p.add_argument("--seconds", type=float, default=None, help="ปิด --overlay เองหลังกี่วิ")
    args = p.parse_args(argv)

    gui = not (args.cli or args.ask or args.check or args.screenshot or args.overlay
               or args.ai_watch is not None or args.sandbox is not None or args.record
               or args.train is not None or args.gpu_info or args.bg_test is not None)
    if args.gui:
        from crbot.gui import run_gui
        run_gui(args.config)
        return 0
    if gui:                                           # default: Web Dashboard
        _console_utf8()
        from crbot.web import serve
        serve(args.config, host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    _console_utf8()
    if args.sandbox is not None:
        from crbot import sandbox
        sandbox.main(args.sandbox)
        return 0

    try:
        overrides = ask_options() if args.ask else {}
        if args.device:
            overrides.setdefault("learn", {})["device"] = args.device
        settings = load_settings(args.config, overrides or None)
    except SettingsError as exc:
        print(f"❌ {exc}")
        return 2

    if (args.check or args.screenshot or args.ai_watch is not None or args.overlay
            or args.record or args.train is not None or args.gpu_info or args.bg_test is not None):
        from crbot import tools
        try:
            if args.check:
                tools.check(settings)
            elif args.screenshot:
                tools.screenshot(settings)
            elif args.ai_watch is not None:
                tools.ai_watch(settings, seconds=args.ai_watch or None)
            elif args.record:
                tools.record(settings)
            elif args.train is not None:
                tools.train_model(settings, epochs=args.train or None)
            elif args.gpu_info:
                tools.gpu_info(settings)
            elif args.bg_test is not None:
                tools.bg_test(settings, seconds=args.bg_test or 10.0)
            else:
                from crbot.overlay import run_overlay
                run_overlay(settings, seconds=args.seconds)
        except KeyboardInterrupt:
            print("🛑 หยุดโดยผู้ใช้")
        except Exception as exc:
            print(f"❌ {type(exc).__name__}: {exc}")
            return 1
        return 0

    from crbot.bot import Bot
    bot = Bot(settings)
    try:
        bot.run()
    except KeyboardInterrupt:
        bot.stop()
        print("🛑 หยุดโดยผู้ใช้")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
