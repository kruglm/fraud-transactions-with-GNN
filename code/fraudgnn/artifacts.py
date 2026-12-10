"""Serialization and process memory measurements shared by entry points."""
import hashlib
import json
import os
import threading

import numpy as np
import psutil


def json_write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sample_manifest(output, dataset, **cohorts):
    """Store exact transaction IDs privately and population hashes for public verification."""
    ids_by_split, manifest = {}, {}
    for name, rows in cohorts.items():
        ids = np.asarray(dataset.ids[rows], dtype="<i8")
        population = np.unique(ids)
        if len(population) != len(ids):
            raise ValueError(f"Cohort {name} has duplicate transactions")
        ids_by_split[name] = ids
        manifest[name] = {
            "n_unique": len(population), "n_positive": int(dataset.labels[rows].sum()),
            "sha256_ordered_ids_int64_le": hashlib.sha256(ids.tobytes()).hexdigest(),
            "sha256_sorted_ids_int64_le": hashlib.sha256(population.tobytes()).hexdigest(),
        }
    np.savez_compressed(output/"transaction_ids.npz", **ids_by_split)
    return manifest


class PeakMemory:
    def __init__(self, gpu=False):
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.rss = 0
        self.gpu = None
        self.nvml = None
        if gpu:
            self._open_nvml()

    def _open_nvml(self):
        try:
            import pynvml
        except (ImportError, OSError):
            return
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError:
            return
        try:
            self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        except pynvml.NVMLError:
            pynvml.nvmlShutdown()
            return
        self.nvml = pynvml

    def _measure(self):
        self.rss = max(self.rss, self.process.memory_info().rss)
        if self.nvml is None:
            return
        try:
            usage = sum(
                process.usedGpuMemory for handle in self.handles
                for process in self.nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                if process.pid == os.getpid() and isinstance(process.usedGpuMemory, int)
                and 0 <= process.usedGpuMemory < 2**63
            )
            self.gpu = max(self.gpu or 0, usage)
        except self.nvml.NVMLError:
            pass

    def _sample(self):
        while not self.stop.is_set():
            self._measure()
            self.stop.wait(.1 if self.nvml is not None else .025)

    def __enter__(self):
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join()
        self._measure()
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
