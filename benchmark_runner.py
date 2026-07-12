"""Run external SHOC/Rodinia workloads and record raw timings.

The runner intentionally does not ship benchmark binaries. Point the JSON
configuration at locally built SHOC/Rodinia executables and it will produce a
CSV suitable for ``empirical_analysis.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path
from statistics import mean


def run_command(command: str, repeats: int, metric_regex: str | None) -> tuple[float, str]:
    elapsed = []
    captured = []
    pattern = re.compile(metric_regex) if metric_regex else None
    parsed_values = []

    for _ in range(repeats):
        start = time.perf_counter()
        proc = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
        wall_ms = (time.perf_counter() - start) * 1000.0
        elapsed.append(wall_ms)
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        captured.append(output.strip())
        if pattern:
            match = pattern.search(output)
            if match:
                parsed_values.append(float(match.group(1)))

    metric_ms = mean(parsed_values) if parsed_values else mean(elapsed)
    return metric_ms, "\n---RUN---\n".join(captured)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="JSON workload configuration")
    parser.add_argument("--out", required=True, help="CSV output path")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows = []
    for item in config["workloads"]:
        baseline_ms, baseline_log = run_command(
            item["baseline_command"], args.repeats, item.get("runtime_ms_regex")
        )
        perturbed_ms, perturbed_log = run_command(
            item["perturbed_command"], args.repeats, item.get("runtime_ms_regex")
        )
        migration_ms = 0.0
        if item.get("migration_command"):
            migration_ms, _ = run_command(item["migration_command"], args.repeats, item.get("runtime_ms_regex"))

        rows.append(
            {
                "suite": item["suite"],
                "workload": item["workload"],
                "stress_mode": item["stress_mode"],
                "xi_pred": item["xi_pred"],
                "r0": item["r0"],
                "r1": item["r1"],
                "baseline_ms": baseline_ms,
                "perturbed_ms": perturbed_ms,
                "migration_ms": migration_ms,
                "baseline_command": item["baseline_command"],
                "perturbed_command": item["perturbed_command"],
                "baseline_log": baseline_log.replace("\r", " ").replace("\n", " "),
                "perturbed_log": perturbed_log.replace("\r", " ").replace("\n", " "),
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
