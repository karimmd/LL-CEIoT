#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Sequence


ALGORITHMS_DIR = Path(__file__).resolve().parents[1] / "algorithms"
sys.path.insert(0, str(ALGORITHMS_DIR))

from system_energy_calculator import SystemEnergyCalculator, TaskEnergyState


def calculate(input_data: Dict[str, Any]) -> Dict[str, Any]:
    calculator = SystemEnergyCalculator.from_config(input_data.get("energy_model", {}))
    tasks = [TaskEnergyState.from_dict(item) for item in input_data.get("tasks", [])]
    if not tasks:
        raise ValueError("input must contain at least one task")

    result = calculator.calculate_system(tasks)
    result["analysis_metadata"] = {
        **input_data.get("analysis_metadata", {}),
        "analysis_type": "analytical_energy_estimation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "github/scripts/calculate_system_energy.py",
    }
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the manuscript five-component system-energy model"
    )
    parser.add_argument("input", type=Path, help="Energy-model input JSON")
    parser.add_argument(
        "--output",
        type=Path,
        help="Write result JSON here; otherwise print it to stdout",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    with args.input.open("r", encoding="utf-8") as handle:
        input_data = json.load(handle)

    result = calculate(input_data)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
