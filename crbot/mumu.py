"""MuMuPlayer discovery: find adb.exe and the instance's adb serial.

Neither original project knew MuMu (one was LDPlayer-only, the other hard-coded port 7555).
Order of attempts for the serial:
  1. device.serial from config (explicit = fail closed, never swapped for another device —
     the cookierun-classic rule),
  2. MuMuManager.exe `info -v <index>` -> adb_host_ip:adb_port,
  3. MuMu 12/nx default 127.0.0.1:(16384 + 32*index), legacy MuMu 6 127.0.0.1:7555,
  4. any device `adb devices` already lists.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_SEARCH_BASES = (
    r"C:\Program Files\Netease",
    r"C:\Program Files (x86)\Netease",
    r"D:\Program Files\Netease",
    r"D:\Netease",
    r"E:\Program Files\Netease",
)
_SUBDIRS = ("nx_main", "shell", "")
_UNINSTALL_KEYS = (
    ("HKEY_LOCAL_MACHINE", r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    ("HKEY_LOCAL_MACHINE", r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
    ("HKEY_CURRENT_USER", r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
)


def install_dir(install_location: str, uninstall_string: str) -> str:
    """Folder of an installed program from its uninstall entry: InstallLocation, else the folder
    of the uninstaller ('"C:\\X\\uninstall.exe" /S' -> 'C:\\X')."""
    loc = (install_location or "").strip().strip('"')
    if loc:
        return loc
    u = (uninstall_string or "").strip()
    if not u:
        return ""
    exe = u.split('"')[1] if u.startswith('"') else u.split(" ")[0]
    return str(Path(exe).parent)


def registry_roots() -> list[Path]:
    """Where Windows says MuMu is installed: works whatever drive or folder the user picked."""
    try:
        import winreg
    except ImportError:
        return []
    out: list[Path] = []
    for hive_name, path in _UNINSTALL_KEYS:
        try:
            root = winreg.OpenKey(getattr(winreg, hive_name), path)
        except OSError:
            continue
        with root:
            i = 0
            while True:
                try:
                    name = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                try:
                    with winreg.OpenKey(root, name) as k:
                        def val(n: str) -> str:
                            try:
                                return str(winreg.QueryValueEx(k, n)[0])
                            except OSError:
                                return ""
                        if "mumu" not in val("DisplayName").lower():
                            continue
                        d = install_dir(val("InstallLocation"), val("UninstallString"))
                except OSError:
                    continue
                if d and Path(d).is_dir() and Path(d) not in out:
                    out.append(Path(d))
    return out


def mumu_dirs() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get("MUMU_HOME")
    if env:
        roots.append(Path(env))
    roots.extend(r for r in registry_roots() if r not in roots)
    for base in _SEARCH_BASES:
        b = Path(base)
        try:
            if b.is_dir():
                roots.extend(sorted(p for p in b.iterdir()
                                    if p.is_dir() and "mumu" in p.name.lower()))
        except OSError:
            continue
    out: list[Path] = []
    for root in roots:
        for sub in _SUBDIRS:
            d = root / sub if sub else root
            if d not in out and ((d / "adb.exe").is_file() or (d / "MuMuManager.exe").is_file()):
                out.append(d)
    return out


def find_adb(user_path: str = "") -> str:
    if user_path:
        p = Path(user_path)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"device.adb_path ไม่มีไฟล์นี้: {user_path}")
    for d in mumu_dirs():
        if (d / "adb.exe").is_file():
            return str(d / "adb.exe")
    which = shutil.which("adb")
    if which:
        return which
    raise FileNotFoundError(
        "ไม่พบ adb.exe — ติดตั้ง MuMuPlayer หรือใส่ device.adb_path ใน config.yaml")


def find_manager() -> str | None:
    for d in mumu_dirs():
        if (d / "MuMuManager.exe").is_file():
            return str(d / "MuMuManager.exe")
    return None


def parse_info(text: str, index: int) -> dict:
    """MuMuManager prints either {"<index>": {...}} (with -v all) or the instance dict."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    inner = data.get(str(index))
    if isinstance(inner, dict):
        return inner
    return data


def mumu_info(index: int = 0, manager: str | None = None) -> dict:
    manager = manager or find_manager()
    if not manager:
        return {}
    try:
        out = subprocess.run([manager, "info", "-v", str(index)], capture_output=True,
                             text=True, timeout=15, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return parse_info(out.stdout, index)


def candidate_serials(index: int = 0, info: dict | None = None) -> list[str]:
    out: list[str] = []
    info = info or {}
    ip, port = info.get("adb_host_ip"), info.get("adb_port")
    if ip and port:
        out.append(f"{ip}:{port}")
    out.append(f"127.0.0.1:{16384 + 32 * int(index)}")
    if int(index) == 0:
        out.append("127.0.0.1:7555")
    out.append(f"127.0.0.1:{5555 + 2 * int(index)}")
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def adb_run(adb: str, *args: str, timeout: float = 15, text: bool = True):
    return subprocess.run([adb, *args], capture_output=True, text=text, timeout=timeout,
                          creationflags=NO_WINDOW)


def ready_devices(adb: str) -> list[str]:
    try:
        out = adb_run(adb, "devices", timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    devs = []
    for line in out.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            devs.append(parts[0])
    return devs


def connect_serial(adb: str, serial: str) -> bool:
    try:
        if ":" in serial:
            adb_run(adb, "connect", serial, timeout=10)
        st = adb_run(adb, "-s", serial, "get-state", timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return st.returncode == 0 and st.stdout.strip() == "device"


def discover_serial(adb: str, requested: str = "", index: int = 0, log=print) -> str:
    requested = (requested or "").strip()
    if requested:
        if connect_serial(adb, requested):
            return requested
        raise ConnectionError(
            f"ต่อ {requested} ไม่ได้ — เปิด MuMu ให้บูตเสร็จก่อน หรือแก้ device.serial ใน config.yaml")
    info = mumu_info(index)
    if info.get("is_android_started") is False:
        log(f"⚠️ MuMu อินสแตนซ์ {index} ยังไม่ได้เปิด Android — เปิดเกมใน MuMu ก่อนกดเริ่ม")
    for serial in candidate_serials(index, info):
        if connect_serial(adb, serial):
            return serial
    ready = ready_devices(adb)
    if ready:
        log(f"⚠️ ไม่เจอพอร์ต MuMu มาตรฐาน — ใช้ {ready[0]} ที่ adb เห็นอยู่")
        return ready[0]
    raise ConnectionError("หา MuMu ผ่าน adb ไม่เจอ — เปิด MuMu และเกมก่อน แล้วลองใหม่")


def instance_name(index: int = 0) -> str:
    return str(mumu_info(index).get("name") or "")
