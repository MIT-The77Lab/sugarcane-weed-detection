import time
import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path

RUNS = Path("runs_yolo11/")
IMGSZ = 640
WARMUP = 20
N = 200   # number of timed iterations

def benchmark(model_path):
    model = YOLO(model_path).model.to("cuda").eval()
    x = torch.randn(1, 3, IMGSZ, IMGSZ, device="cuda")

    # warmup
    for _ in range(WARMUP):
        _ = model(x)
    torch.cuda.synchronize()

    times = []
    for _ in range(N):
        torch.cuda.synchronize()
        t0 = time.time()
        _ = model(x)
        torch.cuda.synchronize()
        times.append(time.time() - t0)

    return float(np.mean(times))


def main():
    for run in sorted(RUNS.iterdir()):
        best = run / "weights" / "best.pt"
        if not best.exists():
            continue

        t = benchmark(str(best))
        print(f"{run.name:20s}: {t:.6f} s")


if __name__ == "__main__":
    main()
