#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


ALGORITHMS_DIR = Path(__file__).resolve().parents[1] / "algorithms"
sys.path.insert(0, str(ALGORITHMS_DIR))

from system_energy_calculator import SystemEnergyCalculator, TaskEnergyState


COMPONENT_KEYS = (
    "computational_energy_j",
    "communication_energy_j",
    "idle_energy_j",
    "memory_energy_j",
    "quantization_energy_j",
)


def _calculate_replication(
    replication: Mapping[str, Any],
    default_energy_model: Mapping[str, Any],
) -> Dict[str, float]:
    energy_model = replication.get("energy_model", default_energy_model)
    calculator = SystemEnergyCalculator.from_config(energy_model)
    tasks = [TaskEnergyState.from_dict(item) for item in replication.get("tasks", [])]
    if not tasks:
        raise ValueError("every replication must contain at least one task")
    return calculator.calculate_system(tasks)["system_total"]


def generate_curve(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    duration_s = float(manifest["evaluation_window_seconds"])
    if duration_s <= 0:
        raise ValueError("evaluation_window_seconds must be positive")

    default_energy_model = manifest.get("energy_model", {})
    power_measurements: Dict[str, Any] = {}
    cases = list(manifest.get("device_counts", []))
    device_count_values = [int(case["number_of_devices"]) for case in cases]
    if len(set(device_count_values)) != len(device_count_values):
        duplicates = sorted({
            value for value in device_count_values
            if device_count_values.count(value) > 1
        })
        raise ValueError(f"duplicate device count: {duplicates}")

    for case in cases:
        number_of_devices = int(case["number_of_devices"])
        if number_of_devices <= 0:
            raise ValueError("number_of_devices must be positive")
        replications = case.get("replications", [])
        if not replications:
            raise ValueError(
                f"device count {number_of_devices} must contain replications"
            )

        totals = [
            _calculate_replication(replication, default_energy_model)
            for replication in replications
        ]
        total_energies = [item["total_energy_j"] for item in totals]
        mean_energy_j = statistics.mean(total_energies)
        std_energy_j = statistics.stdev(total_energies) if len(totals) > 1 else 0.0
        component_means = {
            key: statistics.mean(item[key] for item in totals)
            for key in COMPONENT_KEYS
        }

        power_measurements[f"{number_of_devices}_devices"] = {
            "measurement_duration_s": duration_s,
            "replication_count": len(totals),
            "replication_total_energy_j": total_energies,
            "component_mean_energy_j": component_means,
            "statistics": {
                "mean_power_w": mean_energy_j / duration_s,
                "std_power_w": std_energy_j / duration_s,
                "total_energy_j": mean_energy_j,
                "std_energy_j": std_energy_j,
            },
        }

    if not power_measurements:
        raise ValueError("manifest must contain at least one device-count case")

    return {
        "analysis_metadata": {
            **manifest.get("analysis_metadata", {}),
            "analysis_type": "analytical_energy_estimation",
            "energy_model": SystemEnergyCalculator.MODEL_ID,
            "generator": "github/scripts/generate_energy_curve.py",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "uncertainty_definition": "sample standard deviation across replications",
        },
        "analytical_configuration": {
            "iot_device_counts": [
                int(case["number_of_devices"])
                for case in manifest.get("device_counts", [])
            ],
            "runs_per_configuration": {
                str(case["number_of_devices"]): len(case.get("replications", []))
                for case in manifest.get("device_counts", [])
            },
            "evaluation_window_seconds": duration_s,
        },
        "power_measurements": power_measurements,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an energy curve from five-component replications"
    )
    parser.add_argument("manifest", type=Path, help="Curve manifest JSON")
    parser.add_argument("--output", required=True, type=Path, help="Result JSON")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    raw_manifest = args.manifest.read_bytes()
    manifest = json.loads(raw_manifest)
    result = generate_curve(manifest)
    result["analysis_metadata"]["input_sha256"] = hashlib.sha256(
        raw_manifest
    ).hexdigest()
    result["analysis_metadata"]["input_file"] = str(args.manifest)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
