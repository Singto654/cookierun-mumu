"""Pick the compute device for training / running the learned AI.

  auto   — NVIDIA CUDA, else AMD (ROCm build or DirectML), else CPU
  cpu    — always CPU
  nvidia — CUDA (needs the CUDA build of PyTorch:  install.ps1 -Gpu nvidia)
  amd    — ROCm build of PyTorch if installed, else DirectML (install.ps1 -Gpu amd)
An explicit choice that this machine cannot use falls back to CPU with a clear warning.
"""
from __future__ import annotations

DEVICES = ("auto", "cpu", "nvidia", "amd")
INSTALL_HINT = {
    "nvidia": "powershell -ExecutionPolicy Bypass -File install.ps1 -Gpu nvidia",
    "amd": "powershell -ExecutionPolicy Bypass -File install.ps1 -Gpu amd",
}


def _cuda(torch):
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def _directml():
    try:
        import torch_directml
        return torch_directml if torch_directml.is_available() else None
    except Exception:
        return None


def available() -> dict:
    """What this machine/venv can use right now."""
    out = {"torch": False, "nvidia": None, "amd_rocm": None, "amd_directml": None}
    try:
        import torch
    except Exception:
        return out
    out["torch"] = torch.__version__
    if _cuda(torch):
        name = torch.cuda.get_device_name(0)
        if getattr(torch.version, "hip", None):
            out["amd_rocm"] = name
        else:
            out["nvidia"] = name
    dml = _directml()
    if dml is not None:
        try:
            out["amd_directml"] = dml.device_name(0)
        except Exception:
            out["amd_directml"] = "DirectML"
    return out


def resolve(choice: str = "auto", log=print):
    """(torch.device, label). Never raises for a missing GPU — falls back to CPU."""
    import torch
    choice = (choice or "auto").lower()
    if choice not in DEVICES:
        raise ValueError(f"learn.device ต้องเป็น {', '.join(DEVICES)}")
    # Register DirectML BEFORE any autograd work in this process: the autograd engine sizes
    # its per-device queues on the first backward(), and a device registered later crashes
    # backward with "device_ready_queues_" INTERNAL ASSERT (measured: CPU train -> AMD train).
    _directml()
    if choice != "cpu":
        if _cuda(torch):
            hip = bool(getattr(torch.version, "hip", None))
            name = torch.cuda.get_device_name(0)
            if choice in ("auto", "nvidia") and not hip:
                return torch.device("cuda"), f"NVIDIA CUDA ({name})"
            if choice in ("auto", "amd") and hip:
                return torch.device("cuda"), f"AMD ROCm ({name})"
        if choice in ("auto", "amd"):
            dml = _directml()
            if dml is not None:
                try:
                    name = dml.device_name(0)
                except Exception:
                    name = "GPU"
                return dml.device(), f"AMD DirectML ({name})"
        if choice in ("nvidia", "amd"):
            log(f"⚠️ เลือก {choice} แต่เครื่อง/PyTorch นี้ใช้ไม่ได้ — ใช้ CPU แทน "
                f"(ติดตั้งด้วย: {INSTALL_HINT[choice]})")
    return torch.device("cpu"), "CPU"
