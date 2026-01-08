# src/hsf/utils/profiler.py

import time
from typing import Optional

import torch


class EpochProfiler:
    """
    简单 epoch 级性能统计：
    - wall time（秒）
    - GPU 最大显存（字节）
    """

    def __init__(self, use_cuda: Optional[bool] = None):
        if use_cuda is None:
            use_cuda = torch.cuda.is_available()
        self.use_cuda = use_cuda
        self.wall_time: Optional[float] = None
        self.max_mem_bytes: Optional[int] = None

    def __enter__(self):
        self._t0 = time.time()
        if self.use_cuda:
            torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.wall_time = time.time() - self._t0
        if self.use_cuda:
            self.max_mem_bytes = int(torch.cuda.max_memory_allocated())
        else:
            self.max_mem_bytes = None
