import torch


def reserve_gpu_memory(reserve_bytes):
    """Caps this process so `reserve_bytes` of currently free VRAM stays free for other users of the GPU."""
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction((free - reserve_bytes) / total)
