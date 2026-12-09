"""Порівняння станів Instinct: еталон (RNK=0) ↔ RNK (tests/rnk_run.py)."""
import sys
import numpy as np
import ml_dtypes

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
ulp = lambda x: np.maximum(np.abs(x) * 2.0 ** -7, 1e-38)
for it in range(6):
    row = []
    for k in sorted(a.files):
        if not k.startswith(f"{it}."):
            continue
        x, y = a[k].astype(np.float64), b[k].astype(np.float64)
        kind = k.split(".")[1]
        if kind in ("p", "m"):
            du = np.abs(x - y) / ulp(np.maximum(np.abs(x), np.abs(y)))
            rms = np.sqrt(np.mean(x * x)) + 1e-30
            row.append(f"{k[len(str(it)) + 1:]}: same {np.mean(x == y):.3f} max {du.max():.2f}ulp bias {np.mean(y - x) / rms:+.1e}")
        else:
            rel = np.max(np.abs(x - y) / (np.abs(x) + 1e-30)) if x.size else 0.0
            if rel > 0:
                row.append(f"{k[len(str(it)) + 1:]}: rel {rel:.1e}")
    print(f"step {it}: " + " | ".join(row))
