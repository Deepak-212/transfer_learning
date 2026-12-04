"""Hardware and software description, logged with every run."""
import os
import platform
import shutil
import socket
import subprocess


def _ram_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round(vm.total / 1e9, 1), round(vm.available / 1e9, 1)
    except ImportError:
        try:
            info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
            kb = lambda k: int(info[k].split()[0]) * 1024 / 1e9
            return round(kb("MemTotal"), 1), round(kb("MemAvailable"), 1)
        except Exception:
            return None, None


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def nvidia_smi(query="name,memory.total,memory.used,utilization.gpu,driver_version"):
    """Rows from nvidia-smi, or [] if there is no NVIDIA GPU / driver."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode != 0:          # e.g. "NVIDIA-SMI has failed ... couldn't communicate with the driver"
            return []
        return [[x.strip() for x in line.split(",")] for line in r.stdout.strip().splitlines() if line.strip()]
    except Exception:
        return []


def nvidia_smi_error():
    """nvidia-smi's error message if it is installed but fails (driver not loaded), else None."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
        return None if r.returncode == 0 else (r.stdout + r.stderr).strip()[:300]
    except Exception as e:
        return str(e)


def hardware_info() -> dict:
    import ale_py
    import gymnasium
    import stable_baselines3
    import torch

    ram_total, ram_avail = _ram_gb()
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / 1e9, 1)})
    smi = nvidia_smi("driver_version")
    return {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": ram_total,
        "ram_available_gb": ram_avail,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpus": gpus,
        "nvidia_driver": smi[0][0] if smi else None,
        "nvidia_smi_error": nvidia_smi_error(),
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
        "ale_py": ale_py.__version__,
    }
