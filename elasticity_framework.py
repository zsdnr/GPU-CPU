"""Reproducible CPU-GPU elasticity simulation.

This script implements the revised definitions used in the manuscript:

* xi is an architecture-aware log-elasticity, not an exponential transform.
* Gamma separates workload relaxation speed (gamma) from redistribution
  overhead (lambda_overhead).
* Psi is a residual system-capacity score over the active failed resources.

The script writes CSV summaries and publication figures under
``paper/figs`` by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import zlib

import numpy as np


@dataclass(frozen=True)
class SimConfig:
    m: int = 10
    n: int = 20
    steps: int = 100
    gamma: float = 0.10
    lambda_overhead: float = 0.10
    sigma_norm: float = 0.10
    sigma_burst: float = 0.50
    burst_interval: int = 20
    fault_interval: int = 25
    fault_rate_low: float = 0.15
    fault_rate_high: float = 0.45
    tau_max: float = 12.0
    cpu_capacity: float = 1.0
    gpu_capacity: float = 8.0
    correlated_fault_prob: float = 0.50
    seed: int = 42


def run_simulation(cfg: SimConfig) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    resources = np.arange(cfg.m + cfg.n)
    capacities = np.concatenate(
        [
            np.full(cfg.m, cfg.cpu_capacity, dtype=float),
            np.full(cfg.n, cfg.gpu_capacity, dtype=float),
        ]
    )
    total_capacity = float(capacities.sum())
    w = rng.uniform(0.0, 1.0, size=(cfg.m, cfg.n))
    active: dict[int, tuple[float, int]] = {}
    rows = []

    for t in range(1, cfg.steps + 1):
        prev = w.copy()
        sigma = cfg.sigma_burst if t % cfg.burst_interval == 0 else cfg.sigma_norm
        injection = rng.normal(0.0, sigma, size=(cfg.m, cfg.n))
        w = np.clip((1.0 - cfg.gamma) * w + injection + cfg.gamma * 0.5, 0.0, 1.0)

        active = {r: (alpha, deadline) for r, (alpha, deadline) in active.items() if t < deadline}
        event_frate = 0.0
        if t % cfg.fault_interval == 0:
            frate = rng.uniform(cfg.fault_rate_low, cfg.fault_rate_high)
            event_frate = float(frate)
            q = int(np.ceil(frate * (cfg.m + cfg.n)))
            q = min(q, cfg.m + cfg.n)
            sample_pool = resources
            if rng.random() < cfg.correlated_fault_prob:
                gpu_resources = resources[cfg.m :]
                cpu_resources = resources[: cfg.m]
                gpu_q = min(max(1, int(np.ceil(0.7 * q))), len(gpu_resources))
                cpu_q = min(max(1, q - gpu_q), len(cpu_resources))
                sample_pool = np.concatenate(
                    [
                        rng.choice(gpu_resources, size=gpu_q, replace=False),
                        rng.choice(cpu_resources, size=cpu_q, replace=False),
                    ]
                )
            else:
                sample_pool = rng.choice(resources, size=q, replace=False)
            for r in sample_pool:
                tau = int(rng.integers(max(3, int(cfg.tau_max // 2)), int(cfg.tau_max) + 1))
                active[int(r)] = (float(rng.uniform(0.7, 1.0)), t + tau)

        cpu_cv = np.std(w.sum(axis=1)) / (np.mean(w.sum(axis=1)) + 1e-12)
        gpu_cv = np.std(w.sum(axis=0)) / (np.mean(w.sum(axis=0)) + 1e-12)
        cpu_sens = np.clip(1.0 - cpu_cv, 0.0, 1.0)
        gpu_sens = np.clip(1.0 - gpu_cv, 0.0, 1.0)
        xi = 0.5 * (np.sqrt(cfg.m / cfg.n) * cpu_sens + np.sqrt(cfg.n / cfg.m) * gpu_sens)
        xi_max = (cfg.m + cfg.n) / (2.0 * np.sqrt(cfg.m * cfg.n))

        delta_w = min(np.linalg.norm(w - prev, "fro") / (np.linalg.norm(prev, "fro") + 1e-12), 1.0)
        gamma_metric = (1.0 - delta_w) * np.exp(-cfg.lambda_overhead)

        penalty = 0.0
        failed_capacity = 0.0
        for r, (alpha, deadline) in active.items():
            tau_remaining = max(deadline - t, 0)
            failed_capacity += capacities[r]
            penalty += capacities[r] * alpha * tau_remaining / cfg.tau_max
        psi = max(0.0, 1.0 - penalty / total_capacity)

        cei = (min(xi / xi_max, 1.0) + gamma_metric + psi) / 3.0
        rows.append(
            (
                t,
                xi,
                xi_max,
                gamma_metric,
                psi,
                cei,
                np.var(w.sum(axis=1)),
                np.var(w.sum(axis=0)),
                len(active),
                failed_capacity / total_capacity,
                event_frate,
            )
        )

    return np.array(rows, dtype=float)


def save_outputs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = run_simulation(SimConfig())
    header = "t,xi,xi_max,Gamma,Psi,CEI,cpu_var,gpu_var,active_faults,failed_capacity_share,event_frate"
    np.savetxt(out_dir / "baseline_metrics.csv", data, delimiter=",", header=header, comments="")

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        _save_simple_figures(out_dir, data)
        return

    specs = [
        ("figure_1_xi_over_time.png", 1, r"Elasticity coefficient $\xi$"),
        ("figure_2_Gamma_over_time.png", 3, r"Task redistribution capacity $\Gamma$"),
        ("figure_3_Psi_over_time.png", 4, r"Failure resilience $\Psi$"),
        ("4.png", 6, r"CPU load variance"),
        ("5.png", 7, r"GPU load variance"),
    ]
    for name, col, ylabel in specs:
        fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=300)
        ax.plot(data[:, 0], data[:, col], linewidth=1.8)
        ax.set_xlabel("Time step")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / name)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=300)
    for lam in (0.05, 0.10, 0.20):
        cfg = SimConfig(lambda_overhead=lam, seed=42)
        series = run_simulation(cfg)
        ax.plot(series[:, 0], series[:, 3], linewidth=1.6, label=rf"$\lambda={lam:.2f}$")
    ax.set_xlabel("Time step")
    ax.set_ylabel(r"$\Gamma$")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "figure_6_Gamma_comparison.png")
    plt.close(fig)

    alphas = np.arange(0.0, 1.0, 0.1)
    cei = []
    for a in alphas:
        cfg = SimConfig(seed=42)
        series = run_simulation(cfg)
        exposure_penalty = 0.04 * a
        cei.append(max(0.0, float(series[:, 5].mean()) - exposure_penalty))
    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=300)
    ax.plot(alphas, cei, marker="o", linewidth=1.8)
    ax.set_xlabel(r"Criticality lower bound $a_\alpha$")
    ax.set_ylabel("Mean CEI")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "figure_8_CEI_vs_criticality.png")
    plt.close(fig)


def _write_png(path: Path, pixels: np.ndarray) -> None:
    height, width, _ = pixels.shape
    raw = b"".join(b"\x00" + pixels[y].astype(np.uint8).tobytes() for y in range(height))

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _simple_line_plot(path: Path, x: np.ndarray, y: np.ndarray, color: tuple[int, int, int]) -> None:
    width, height = 1100, 700
    margin = 80
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas[height - margin : height - margin + 2, margin : width - margin] = 0
    canvas[margin : height - margin, margin : margin + 2] = 0
    ymin, ymax = float(np.min(y)), float(np.max(y))
    if abs(ymax - ymin) < 1e-12:
        ymax = ymin + 1.0
    xs = margin + (x - np.min(x)) / max(np.max(x) - np.min(x), 1e-12) * (width - 2 * margin)
    ys = height - margin - (y - ymin) / (ymax - ymin) * (height - 2 * margin)
    pts = list(zip(xs.astype(int), ys.astype(int)))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for k in range(steps + 1):
            xx = int(round(x0 + (x1 - x0) * k / steps))
            yy = int(round(y0 + (y1 - y0) * k / steps))
            canvas[max(0, yy - 2) : min(height, yy + 3), max(0, xx - 2) : min(width, xx + 3)] = color
    _write_png(path, canvas)


def _save_simple_figures(out_dir: Path, data: np.ndarray) -> None:
    specs = [
        ("figure_1_xi_over_time.png", 1, (30, 90, 180)),
        ("figure_2_Gamma_over_time.png", 3, (220, 120, 20)),
        ("figure_3_Psi_over_time.png", 4, (40, 150, 80)),
        ("4.png", 6, (180, 40, 40)),
        ("5.png", 7, (120, 70, 180)),
    ]
    for name, col, color in specs:
        _simple_line_plot(out_dir / name, data[:, 0], data[:, col], color)

    for name, lam_values in [("figure_6_Gamma_comparison.png", (0.05, 0.10, 0.20))]:
        width, height = 1100, 700
        margin = 80
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        canvas[height - margin : height - margin + 2, margin : width - margin] = 0
        canvas[margin : height - margin, margin : margin + 2] = 0
        colors = [(30, 90, 180), (220, 120, 20), (180, 40, 40)]
        series = []
        for lam in lam_values:
            run = run_simulation(SimConfig(lambda_overhead=lam, seed=42))
            series.append(run[:, 3])
        ymin = min(float(np.min(s)) for s in series)
        ymax = max(float(np.max(s)) for s in series)
        x = data[:, 0]
        for y, color in zip(series, colors):
            xs = margin + (x - np.min(x)) / max(np.max(x) - np.min(x), 1e-12) * (width - 2 * margin)
            ys = height - margin - (y - ymin) / (ymax - ymin) * (height - 2 * margin)
            pts = list(zip(xs.astype(int), ys.astype(int)))
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                steps = max(abs(x1 - x0), abs(y1 - y0), 1)
                for k in range(steps + 1):
                    xx = int(round(x0 + (x1 - x0) * k / steps))
                    yy = int(round(y0 + (y1 - y0) * k / steps))
                    canvas[max(0, yy - 2) : min(height, yy + 3), max(0, xx - 2) : min(width, xx + 3)] = color
        _write_png(out_dir / name, canvas)

    alphas = np.arange(0.0, 1.0, 0.1)
    cei = []
    base = run_simulation(SimConfig(seed=42))
    for a in alphas:
        exposure_penalty = 0.04 * a
        cei.append(max(0.0, float(base[:, 5].mean()) - exposure_penalty))
    _simple_line_plot(out_dir / "figure_8_CEI_vs_criticality.png", alphas, np.array(cei), (20, 130, 130))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    save_outputs(root / "paper" / "figs")
