# src/training/profiler.py
"""Client-level compute + hardware profiling for FL experiments."""
import os
import io
import time
import json
import socket
import platform
import threading
from dataclasses import dataclass, asdict, field

import psutil
import torch

try:
    import pynvml
    _NVML_AVAILABLE = True
except ImportError:
    _NVML_AVAILABLE = False


# ---------- Static hardware profile (logged once per run) ----------
@dataclass
class HardwareProfile:
    hostname: str
    platform: str
    processor: str
    cpu_count_physical: int
    cpu_count_logical: int
    cpu_freq_mhz: float
    total_ram_gb: float
    gpu_available: bool = False
    gpu_count: int = 0
    gpu_names: list = field(default_factory=list)
    gpu_total_vram_gb: float = 0.0
    torch_version: str = ""
    cuda_available: bool = False
    cuda_version: str = ""

    @classmethod
    def capture(cls):
        freq = psutil.cpu_freq()
        prof = cls(
            hostname=socket.gethostname(),
            platform=platform.platform(),
            processor=platform.processor() or "unknown",
            cpu_count_physical=psutil.cpu_count(logical=False),
            cpu_count_logical=psutil.cpu_count(logical=True),
            cpu_freq_mhz=freq.max if freq else 0.0,
            total_ram_gb=round(psutil.virtual_memory().total / 1e9, 2),
            torch_version=torch.__version__,
            cuda_available=torch.cuda.is_available(),
            cuda_version=torch.version.cuda or "",
        )
        if _NVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                count = pynvml.nvmlDeviceGetCount()
                prof.gpu_available = count > 0
                prof.gpu_count = count
                for i in range(count):
                    h = pynvml.nvmlDeviceGetHandleByIndex(i)
                    prof.gpu_names.append(pynvml.nvmlDeviceGetName(h))
                    prof.gpu_total_vram_gb += pynvml.nvmlDeviceGetMemoryInfo(h).total / 1e9
                prof.gpu_total_vram_gb = round(prof.gpu_total_vram_gb, 2)
            except Exception:
                prof.gpu_available = False
        return prof

    def to_dict(self):
        return asdict(self)


# ---------- Per-client, per-round compute profiler ----------
class ClientProfiler:
    """Context manager that samples CPU/GPU/RAM while a client trains."""

    def __init__(self, client_id, round_id, device="cpu",
                 gpu_index=0, sample_interval=0.1):
        self.client_id = client_id
        self.round_id = round_id
        self.device = str(device)
        self.gpu_index = gpu_index
        self.sample_interval = sample_interval
        self._samples = []
        self._stop = threading.Event()
        self._thread = None
        self._start_wall = self._end_wall = None
        self._start_cpu = self._end_cpu = None

    # ---- lifecycle ----
    def __enter__(self):
        proc = psutil.Process(os.getpid())
        self._start_wall = time.perf_counter()
        ct = proc.cpu_times()
        self._start_cpu = ct.user + ct.system
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._end_wall = time.perf_counter()
        ct = psutil.Process(os.getpid()).cpu_times()
        self._end_cpu = ct.user + ct.system

    # ---- sampling ----
    def _sample_loop(self):
        proc = psutil.Process(os.getpid())
        nvml_ok = _NVML_AVAILABLE and self.device.startswith("cuda")
        handle = None
        if nvml_ok:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            except Exception:
                nvml_ok = False

        while not self._stop.is_set():
            try:
                snap = {"rss_mb": proc.memory_info().rss / 1e6}
                if nvml_ok:
                    u = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    m = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    snap["gpu_util_pct"] = u.gpu
                    snap["vram_mb"] = m.used / 1e6
                self._samples.append(snap)
            except Exception:
                pass
            self._stop.wait(self.sample_interval)

    # ---- result ----
    def metrics(self):
        rss = [s["rss_mb"] for s in self._samples] or [0.0]
        out = {
            "client_id": self.client_id,
            "round": self.round_id,
            "compute_time_s": round(self._end_wall - self._start_wall, 4),
            "cpu_time_s": round(self._end_cpu - self._start_cpu, 4),
            "ram_peak_mb": round(max(rss), 2),
            "ram_avg_mb": round(sum(rss) / len(rss), 2),
            "n_samples": len(self._samples),
        }
        gpus = [s["gpu_util_pct"] for s in self._samples if "gpu_util_pct" in s]
        vrams = [s["vram_mb"] for s in self._samples if "vram_mb" in s]
        if gpus:
            out["gpu_util_pct_avg"] = round(sum(gpus) / len(gpus), 2)
            out["gpu_util_pct_peak"] = max(gpus)
            out["vram_peak_mb"] = round(max(vrams), 2)
        return out


# ---------- Model transfer-size / simulated network timing ----------
def model_size_bytes(state_dict) -> int:
    """Serialized size of a model update (what would actually be transmitted)."""
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.tell()


def net_transfer_seconds(size_bytes: int, bandwidth_mbps: float) -> float:
    """Simulated one-way transfer time from size (bytes) and bandwidth (Mbit/s)."""
    if bandwidth_mbps <= 0:
        return 0.0
    return (size_bytes * 8) / (bandwidth_mbps * 1e6)