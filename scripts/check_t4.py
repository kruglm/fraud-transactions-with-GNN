"""Profile one epoch on a wide synthetic IEEE-CIS-shaped dataset on a Colab T4."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import torch

from fraudgnn.synthetic import generate


def main():
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise SystemExit("The check requires an NVIDIA T4 CUDA runtime")
    generate(ROOT / "data/raw/t4-check", rows=8192, numeric_features=395)
    output = ROOT / "results/runs/t4-check"
    subprocess.run(
        [sys.executable, "run.py", "--plan", "configs/experiments/colab_t4_check.yaml", "--output", str(output)],
        cwd=ROOT, check=True,
    )
    for path in sorted(output.glob("*/summary.json")):
        result = json.loads(path.read_text())
        timing = result["splits"]["val"]["inference"]
        performance = result["performance"]
        print(result["name"], {
            "training_s": round(performance["training_s"], 3),
            "training_sampling_s": round(performance["training_sampling_s"], 3),
            "inference_s": round(timing["total_s"], 3),
            "forward_s": round(timing["forward_s"], 3),
            "peak_torch_gpu_mib": round(performance["peak_torch_gpu_bytes"]/2**20, 2),
        }, flush=True)


if __name__ == "__main__":
    main()
