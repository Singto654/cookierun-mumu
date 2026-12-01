"""Run counters + per-round history (coins / XP / boxes read on the Result screen with the
digit templates from the user's CookieRun_Bot_Ready_To_Share build)."""
from __future__ import annotations
import time


class Metrics:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._t0 = clock()
        self._cycles: list[float] = []
        self.history: list[dict] = []          # one dict per finished round (web dashboard)
        self.boxes: dict[str, int] = {}

    def add_run(self, cycle_s: float, coins: int | None = None, xp: int | None = None,
                boxes: list[str] | None = None, extra: dict | None = None) -> dict:
        self._cycles.append(max(0.0, float(cycle_s)))
        rec = {"round": len(self._cycles), "at": time.strftime("%H:%M:%S"),
               "cycle_s": round(float(cycle_s), 1), "coins": coins, "xp": xp,
               "boxes": list(boxes or []), **(extra or {})}
        for b in rec["boxes"]:
            self.boxes[b] = self.boxes.get(b, 0) + 1
        self.history.append(rec)
        return rec

    def add_boxes(self, boxes: list[str]) -> None:
        for b in boxes:
            self.boxes[b] = self.boxes.get(b, 0) + 1
        if self.history and boxes:
            self.history[-1]["boxes"] = self.history[-1]["boxes"] + list(boxes)

    def runs(self) -> int:
        return len(self._cycles)

    def uptime_s(self) -> float:
        return max(0.0, self._clock() - self._t0)

    def runs_per_hour(self) -> float:
        up = self.uptime_s()
        return self.runs() / up * 3600.0 if up > 0 else 0.0

    def avg_cycle_s(self) -> float:
        return sum(self._cycles) / len(self._cycles) if self._cycles else 0.0

    def coins_total(self) -> int:
        return sum(r["coins"] or 0 for r in self.history)

    def coins_per_hour(self) -> float:
        up = self.uptime_s()
        return self.coins_total() / up * 3600.0 if up > 0 else 0.0

    def summary(self) -> str:
        s = (f"รอบ={self.runs()}  รอบ/ชม.={self.runs_per_hour():.1f}  "
             f"เฉลี่ย/รอบ={self.avg_cycle_s():.0f}s  เวลาทำงาน={self.uptime_s() / 3600:.2f} ชม.")
        if self.coins_total():
            s += f"  เหรียญที่ได้={self.coins_total():,} ({self.coins_per_hour():,.0f}/ชม.)"
        return s

    def as_dict(self) -> dict:
        return {"runs": self.runs(), "runs_per_hour": round(self.runs_per_hour(), 1),
                "avg_cycle_s": round(self.avg_cycle_s(), 1), "uptime_s": round(self.uptime_s()),
                "coins_total": self.coins_total(), "coins_per_hour": round(self.coins_per_hour()),
                "boxes": dict(self.boxes)}
