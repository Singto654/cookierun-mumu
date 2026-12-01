"""Global keyboard state for demo recording (Windows GetAsyncKeyState — no extra package).

You play in the MuMu window with its key mapping (e.g. Space = jump, Shift = slide); the
recorder reads the same key presses, with timing and hold length, as training labels.
"""
from __future__ import annotations
import threading
import time

VK_CODES = {
    "space": 0x20, "shift": 0x10, "lshift": 0xA0, "rshift": 0xA1, "ctrl": 0x11,
    "alt": 0x12, "enter": 0x0D, "esc": 0x1B, "tab": 0x09,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz"},
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}


def is_down(vk: int) -> bool:
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    except Exception:
        return False


class KeyPoller(threading.Thread):
    """Polls the jump/slide/stop keys every few ms and reports press/release edges."""
    def __init__(self, jump_key: str, slide_key: str, stop_key: str, on_down, on_up,
                 on_stop, state_fn=is_down, clock=time.monotonic, poll_s: float = 0.004):
        super().__init__(daemon=True)
        self._keys = {"jump": VK_CODES[jump_key], "slide": VK_CODES[slide_key]}
        self._stop_vk = VK_CODES[stop_key]
        self._on_down, self._on_up, self._on_stop = on_down, on_up, on_stop
        self._state = state_fn
        self._clock = clock
        self._poll = poll_s
        self._halt = threading.Event()
        self._held = {"jump": False, "slide": False}

    def step(self) -> None:
        now = self._clock()
        for action, vk in self._keys.items():
            down = self._state(vk)
            if down and not self._held[action]:
                self._held[action] = True
                self._on_down(action, now)
            elif not down and self._held[action]:
                self._held[action] = False
                self._on_up(action, now)
        if self._state(self._stop_vk):
            self._on_stop()

    def run(self) -> None:
        while not self._halt.is_set():
            self.step()
            self._halt.wait(self._poll)

    def halt(self) -> None:
        self._halt.set()
