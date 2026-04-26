import torch
import psutil

# GPU/CPU memory helper
def get_cpu_memory_mb():
    try:
        p = psutil.Process()
        return p.memory_info().rss / 1024**2
    except Exception:
        return None

def get_gpu_memory_mb(device=torch.device("cuda")):
    if not torch.cuda.is_available():
        return None
    try:
        dev = device if isinstance(device, torch.device) else torch.device(device)
        allocated = torch.cuda.memory_allocated(dev) / 1024**2
        reserved = torch.cuda.memory_reserved(dev) / 1024**2
        peak = torch.cuda.max_memory_allocated(dev) / 1024**2
        return {"allocated_mb": allocated, "reserved_mb": reserved, "peak_mb": peak}
    except Exception:
        return None