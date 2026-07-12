"""Compute empirical elasticity and overhead calibration from benchmark CSV."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV produced by benchmark_runner.py")
    parser.add_argument("--out", required=True, help="Summary CSV output")
    parser.add_argument("--delta-t", type=float, default=1.0, help="Redistribution interval")
    args = parser.parse_args()

    rows = list(csv.DictReader(Path(args.input).open(encoding="utf-8")))
    out_rows = []
    abs_errors = []
    ape = []
    lambdas = []

    for row in rows:
        r0 = as_float(row, "r0")
        r1 = as_float(row, "r1")
        p0 = 1.0 / as_float(row, "baseline_ms")
        p1 = 1.0 / as_float(row, "perturbed_ms")
        xi_emp = ((p1 - p0) / p0) / ((r1 - r0) / r0)
        xi_pred = as_float(row, "xi_pred")
        error = abs(xi_pred - xi_emp)
        pct_error = error / max(abs(xi_emp), 1e-12) * 100.0
        overhead_factor = as_float(row, "baseline_ms") / (
            as_float(row, "baseline_ms") + max(as_float(row, "migration_ms"), 0.0)
        )
        lambda_calibrated = -math.log(max(overhead_factor, 1e-12)) / args.delta_t

        abs_errors.append(error)
        ape.append(pct_error)
        lambdas.append(lambda_calibrated)
        out = dict(row)
        out.update(
            {
                "xi_emp": f"{xi_emp:.6f}",
                "abs_error": f"{error:.6f}",
                "ape_percent": f"{pct_error:.3f}",
                "lambda_calibrated": f"{lambda_calibrated:.6f}",
            }
        )
        out_rows.append(out)

    summary = {
        "suite": "ALL",
        "workload": "MEAN",
        "stress_mode": "aggregate",
        "xi_pred": "",
        "r0": "",
        "r1": "",
        "baseline_ms": "",
        "perturbed_ms": "",
        "migration_ms": "",
        "baseline_command": "",
        "perturbed_command": "",
        "baseline_log": "",
        "perturbed_log": "",
        "xi_emp": "",
        "abs_error": f"{mean(abs_errors):.6f}",
        "ape_percent": f"{mean(ape):.3f}",
        "lambda_calibrated": f"{mean(lambdas):.6f}",
    }
    out_rows.append(summary)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)


if __name__ == "__main__":
    main()
