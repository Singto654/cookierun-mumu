"""Discord webhook notifications (feature from the user's CookieRun_Bot_Ready_To_Share build).

OFF until you paste YOUR webhook URL in the web dashboard and enable it. Messages go out on a
background thread; the URL is never written to the log. Config: data/discord.json.
"""
from __future__ import annotations
import json
import threading
import urllib.request
from pathlib import Path

from .settings import ROOT

CONFIG = Path(ROOT) / "data" / "discord.json"
KINDS = ("round", "boxes", "card", "status")


class Notifier:
    def __init__(self, webhook_url: str = "", enabled: bool = False, notify: dict | None = None):
        self.webhook_url = webhook_url
        self.enabled = enabled
        self.notify = {k: True for k in KINDS} | (notify or {})

    @classmethod
    def load(cls, path=CONFIG) -> "Notifier":
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        return cls(str(d.get("webhook_url") or ""), bool(d.get("enabled")), d.get("notify"))

    def save(self, path=CONFIG) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"webhook_url": self.webhook_url, "enabled": self.enabled,
                                          "notify": self.notify}, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    def public(self) -> dict:
        """For the dashboard: the URL is masked."""
        u = self.webhook_url
        return {"enabled": self.enabled, "notify": self.notify,
                "webhook_set": bool(u), "webhook_hint": (u[:33] + "…" + u[-4:]) if len(u) > 40 else ("" if not u else "set")}

    def valid_url(self) -> bool:
        return self.webhook_url.startswith(("https://discord.com/api/webhooks/",
                                            "https://discordapp.com/api/webhooks/"))

    def send(self, kind: str, text: str, log=print, force: bool = False) -> bool:
        if not force and (not self.enabled or not self.notify.get(kind, False)):
            return False
        if not self.valid_url():
            return False
        body = json.dumps({"content": f"🍪 {text}"[:1900]}).encode("utf-8")

        def post():
            try:
                req = urllib.request.Request(self.webhook_url, data=body, method="POST",
                                             headers={"Content-Type": "application/json",
                                                      "User-Agent": "cookierun-mumu-bot"})
                urllib.request.urlopen(req, timeout=10).close()
            except Exception as exc:
                log(f"⚠️ ส่ง Discord ไม่สำเร็จ: {type(exc).__name__}")
        threading.Thread(target=post, daemon=True).start()
        return True
