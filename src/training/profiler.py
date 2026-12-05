# src/training/profiler.py
"""Client-level compute, hardware, and simulated device power profiling for FL experiments."""
import io
import os
import platform
import socket
import threading
import time
from dataclasses import asdict, dataclass, field

import psutil
import torch

from src.models.common.device import resolve_device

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
        logical = psutil.cpu_count(logical=True) or 1
        physical = psutil.cpu_count(logical=False) or logical
        prof = cls(
            hostname=socket.gethostname(),
            platform=platform.platform(),
            processor=platform.processor() or "unknown",
            cpu_count_physical=physical,
            cpu_count_logical=logical,
            cpu_freq_mhz=round(freq.max, 2) if freq else 0.0,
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
                    name = pynvml.nvmlDeviceGetName(h)
                    if isinstance(name, bytes):
                        name = name.decode("utf-8", errors="replace")
                    prof.gpu_names.append(str(name))
                    prof.gpu_total_vram_gb += pynvml.nvmlDeviceGetMemoryInfo(h).total / 1e9
                prof.gpu_total_vram_gb = round(prof.gpu_total_vram_gb, 2)
            except Exception:
                prof.gpu_available = False
        return prof

    def to_dict(self):
        return asdict(self)


# ---------- Per-client, per-round compute profiler ----------
class ClientProfiler:
    """Context manager that samples CPU/GPU/RAM/power while a client trains."""

    def __init__(
        self,
        client_id,
        round_id,
        device="auto",
        gpu_index=0,
        sample_interval=0.1,
    ):
        self.client_id = client_id
        self.round_id = round_id
        self.device = resolve_device(device)
        self.gpu_index = gpu_index
        self.sample_interval = sample_interval
        self._samples = []
        self._stop = threading.Event()
        self._thread = None
        self._start_wall = None
        self._end_wall = None
        self._start_cpu = None
        self._end_cpu = None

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
                if nvml_ok and handle is not None:
                    u = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    m = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    snap["gpu_util_pct"] = u.gpu
                    snap["vram_mb"] = m.used / 1e6
                    try:
                        snap["gpu_power_w"] = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                    except Exception:
                        pass
                self._samples.append(snap)
            except Exception:
                pass
            self._stop.wait(self.sample_interval)

    def metrics(self):
        compute_time_s = max((self._end_wall or 0.0) - (self._start_wall or 0.0), 0.0)
        cpu_time_s = max((self._end_cpu or 0.0) - (self._start_cpu or 0.0), 0.0)
        logical_cores = psutil.cpu_count(logical=True) or 1
        cpu_util_ratio = min(1.0, max(0.0, cpu_time_s / max(compute_time_s * logical_cores, 1e-6)))

        rss = [s["rss_mb"] for s in self._samples] or [
            psutil.Process(os.getpid()).memory_info().rss / 1e6
        ]
        out = {
            "client_id": self.client_id,
            "round": self.round_id,
            "compute_time_s": round(compute_time_s, 4),
            "cpu_time_s": round(cpu_time_s, 4),
            "cpu_util_ratio": round(cpu_util_ratio, 4),
            "cpu_util_pct_est": round(cpu_util_ratio * 100.0, 2),
            "ram_peak_mb": round(max(rss), 2),
            "ram_avg_mb": round(sum(rss) / len(rss), 2),
            "n_samples": len(self._samples),
        }
        gpus = [s["gpu_util_pct"] for s in self._samples if "gpu_util_pct" in s]
        vrams = [s["vram_mb"] for s in self._samples if "vram_mb" in s]
        powers = [s["gpu_power_w"] for s in self._samples if "gpu_power_w" in s]
        if gpus:
            out["gpu_util_pct_avg"] = round(sum(gpus) / len(gpus), 2)
            out["gpu_util_pct_peak"] = max(gpus)
            out["vram_peak_mb"] = round(max(vrams), 2)
        if powers:
            out["gpu_power_watts_avg"] = round(sum(powers) / len(powers), 3)
            out["gpu_power_watts_peak"] = round(max(powers), 3)
        return out


# ---------- Simulated edge-device power & energy model ----------
@dataclass
class DevicePowerConfig:
    """Power envelope (in Watts) for simulated federated client hardware."""

    idle_power_watts: float = 1.5
    max_compute_power_watts: float = 6.5
    tx_power_watts: float = 1.8
    rx_power_watts: float = 1.2

    @classmethod
    def from_config(cls, power_cfg=None, device="auto"):
        is_cuda = resolve_device(device).startswith("cuda")
        defaults = {
            "idle_power_watts": 3.0 if is_cuda else 1.5,
            "max_compute_power_watts": 15.0 if is_cuda else 6.5,
            "tx_power_watts": 1.8,
            "rx_power_watts": 1.2,
        }
        if isinstance(power_cfg, dict):
            for key in defaults:
                if key in power_cfg and power_cfg[key] is not None:
                    defaults[key] = float(power_cfg[key])
        return cls(**defaults)


def simulate_client_power(
    profiler_metrics: dict,
    training_time_seconds: float,
    upload_time_seconds: float,
    download_time_seconds: float,
    device: str = "auto",
    power_config: DevicePowerConfig | None = None,
) -> dict:
    """
    Estimate client device power (W) and energy (J / Wh) for compute and communication.

    Combines measured CPU/GPU utilization from `ClientProfiler` with a configurable
    edge-device power envelope (`DevicePowerConfig`). When real NVML GPU power is
    sampled on CUDA, those readings are also preserved alongside simulated figures.
    """
    device = resolve_device(device)
    cfg = power_config or DevicePowerConfig.from_config(device=device)

    is_cuda = device.startswith("cuda")
    if is_cuda and "gpu_util_pct_avg" in profiler_metrics:
        utilization = min(1.0, max(0.15, profiler_metrics["gpu_util_pct_avg"] / 100.0))
    else:
        raw_ratio = float(profiler_metrics.get("cpu_util_ratio", 0.0))
        utilization = min(1.0, max(0.15, raw_ratio)) if training_time_seconds > 0 else 0.0

    compute_power_w = cfg.idle_power_watts + (
        cfg.max_compute_power_watts - cfg.idle_power_watts
    ) * utilization

    compute_energy_j = compute_power_w * max(training_time_seconds, 0.0)
    comm_energy_j = (
        cfg.tx_power_watts * max(upload_time_seconds, 0.0)
        + cfg.rx_power_watts * max(download_time_seconds, 0.0)
    )
    comm_time_s = max(upload_time_seconds, 0.0) + max(download_time_seconds, 0.0)
    comm_power_w = (comm_energy_j / comm_time_s) if comm_time_s > 0 else 0.0

    total_energy_j = compute_energy_j + comm_energy_j
    active_time_s = max(training_time_seconds, 0.0) + comm_time_s
    avg_power_w = (total_energy_j / active_time_s) if active_time_s > 0 else cfg.idle_power_watts
    peak_power_w = max(compute_power_w, cfg.tx_power_watts, cfg.rx_power_watts)

    result = {
        "simulated_idle_power_watts": round(cfg.idle_power_watts, 4),
        "simulated_compute_power_watts": round(compute_power_w, 4),
        "simulated_comm_power_watts": round(comm_power_w, 4),
        "simulated_avg_power_watts": round(avg_power_w, 4),
        "simulated_peak_power_watts": round(peak_power_w, 4),
        "simulated_compute_energy_joules": round(compute_energy_j, 4),
        "simulated_comm_energy_joules": round(comm_energy_j, 4),
        "simulated_total_energy_joules": round(total_energy_j, 4),
        "simulated_energy_wh": round(total_energy_j / 3600.0, 6),
    }
    if "gpu_power_watts_avg" in profiler_metrics:
        result["gpu_power_watts_avg"] = profiler_metrics["gpu_power_watts_avg"]
        result["gpu_power_watts_peak"] = profiler_metrics["gpu_power_watts_peak"]
    return result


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
