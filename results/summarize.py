"""Recompute all headline metrics from 250 paired real-environment episodes."""
import csv
from pathlib import Path
import numpy as np

RAW_COLS = ("peak", "final", "win")
REPORT_METRICS = ("peak", "final", "win90", "win95")


def main():
    with Path(__file__).with_name("independent250.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["seed"]) for r in rows] == list(range(42600000, 42600250))
    panels = {}
    for name in (key.removesuffix("_peak") for key in rows[0] if key.endswith("_peak")):
        raw = np.array([[float(r[f"{name}_{k}"]) for k in RAW_COLS] for r in rows])
        assert np.all((raw >= 0) & (raw <= 1))
        assert np.all(raw[:, 1] <= raw[:, 0] + 1e-12)
        assert np.array_equal(raw[:, 2], raw[:, 0] > .95)
        win90 = (raw[:, 0] > .90).astype(np.float64)
        panels[name] = panel = np.column_stack((raw[:, 0], raw[:, 1], win90, raw[:, 2]))
        print(f"{name:10s}   mean peak {100*panel[:,0].mean():.2f}%   "
              f"mean final {100*panel[:,1].mean():.2f}%   "
              f"wins>90% {int(panel[:,2].sum()):3d}/250 ({100*panel[:,2].mean():4.1f}%)   "
              f"wins>95% {int(panel[:,3].sum()):3d}/250")
    draws = np.random.default_rng(26090303).integers(250, size=(20000, 250))
    comparisons = [(name, "bc") for name in panels if name != "bc"]
    comparisons.extend((a, b) for a, b in (
        ("h8_10m", "cql"),
        ("h8_25m", "cql"),
        ("h4_10m", "h4_18m"),
        ("h8_10m", "h8_18m"),
        ("h16_10m", "h16_18m"),
        ("h32_10m", "h32_18m"),
        ("h8_25m", "ppo25m"),
    ) if a in panels and b in panels)
    for candidate, ref in comparisons:
        print(f"\n{candidate} minus {ref} (percentage points, paired 95% bootstrap interval)")
        for metric, col in zip(REPORT_METRICS, (panels[candidate] - panels[ref]).T, strict=True):
            lo, hi = np.percentile(col[draws].mean(axis=1) * 100, (2.5, 97.5))
            print(f"  {metric:6s} {100*col.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
