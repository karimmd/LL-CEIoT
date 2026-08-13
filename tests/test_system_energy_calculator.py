#!/usr/bin/env python3

import math
import sys
import unittest
from pathlib import Path


ALGORITHMS_DIR = Path(__file__).resolve().parents[1] / "algorithms"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(ALGORITHMS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from generate_energy_curve import generate_curve
from multi_objective_optimizer import MultiObjectiveOptimizer, SystemState
from system_energy_calculator import (
    LayerEnergyState,
    NodeEnergyProfile,
    NodeExecution,
    SystemEnergyCalculator,
    TaskEnergyState,
)


def profile(node_id, **overrides):
    values = {
        "node_id": node_id,
        "base_power_polynomial_w": [0.0],
        "dynamic_power_polynomial_w": [0.0],
        "idle_power_w": 0.0,
        "communication_energy_j_per_mb": 0.0,
        "memory_energy_j_per_mb": 0.0,
        "quantization_energy_j_per_gflop": 0.0,
        "kv_cache_mb_per_generated_token": 0.0,
    }
    values.update(overrides)
    return NodeEnergyProfile(**values)


class SystemEnergyCalculatorTests(unittest.TestCase):
    def test_five_component_breakdown_matches_hand_calculation(self):
        calculator = SystemEnergyCalculator([
            profile(
                "edge-1",
                base_power_polynomial_w=[10.0, 2.0],
                dynamic_power_polynomial_w=[1.0],
                idle_power_w=2.0,
                communication_energy_j_per_mb=0.5,
                memory_energy_j_per_mb=0.01,
                quantization_energy_j_per_gflop=0.02,
                kv_cache_mb_per_generated_token=0.1,
            )
        ])
        task = TaskEnergyState(
            task_id="task-1",
            task_data_mb=4.0,
            prompt_tokens=10,
            generated_tokens=5,
            node_executions=[NodeExecution("edge-1", 2.0, 5.0, 0.5)],
            layers=[LayerEnergyState(0, "edge-1", 20.0, 100.0, 0.5)],
        )

        total = calculator.calculate_system([task])["system_total"]

        self.assertTrue(math.isclose(total["computational_energy_j"], 26.0))
        self.assertTrue(math.isclose(total["communication_energy_j"], 2.0))
        self.assertTrue(math.isclose(total["idle_energy_j"], 6.0))
        self.assertTrue(math.isclose(total["memory_energy_j"], 1.005))
        self.assertTrue(math.isclose(total["quantization_energy_j"], 0.2))
        self.assertTrue(math.isclose(total["total_energy_j"], 35.205))

    def test_inter_layer_communication_is_charged_at_cross_node_boundary(self):
        calculator = SystemEnergyCalculator([
            profile("edge-1", communication_energy_j_per_mb=0.5),
            profile("cloud-1"),
        ])
        task = TaskEnergyState(
            task_id="task-2",
            task_data_mb=0.0,
            prompt_tokens=10,
            generated_tokens=5,
            node_executions=[
                NodeExecution("edge-1", 0.0, 0.0, 0.0),
                NodeExecution("cloud-1", 0.0, 0.0, 0.0),
            ],
            layers=[
                LayerEnergyState(
                    0, "edge-1", 1.0, 1.0, 1.0,
                    activation_to_next_mb=0.2,
                    kv_to_next_mb=0.1,
                ),
                LayerEnergyState(1, "cloud-1", 1.0, 1.0, 1.0),
            ],
        )

        result = calculator.calculate_task(task)

        self.assertTrue(math.isclose(
            result["per_node"]["edge-1"]["communication_energy_j"], 1.75
        ))
        self.assertEqual(
            result["per_node"]["cloud-1"]["communication_energy_j"], 0.0
        )

    def test_optimizer_does_not_double_count_transmission_energy(self):
        optimizer = MultiObjectiveOptimizer({
            "lambda1": 0.0,
            "lambda2": 0.0,
            "lambda3": 0.0,
            "lambda4": 1.0,
        })
        state = SystemState(
            total_energy_consumption=10.0,
            total_transmission_energy=3.0,
        )

        self.assertEqual(optimizer.calculate_objective_function(state), 10.0)

    def test_missing_node_profile_is_rejected(self):
        calculator = SystemEnergyCalculator([profile("edge-1")])
        task = TaskEnergyState(
            task_id="task-3",
            task_data_mb=0.0,
            prompt_tokens=0,
            generated_tokens=0,
            node_executions=[NodeExecution("cloud-1", 0.0, 0.0, 0.0)],
        )

        with self.assertRaisesRegex(ValueError, "missing energy profiles"):
            calculator.calculate_task(task)

    def test_curve_generator_aggregates_independent_replications(self):
        node_profile = {
            "node_id": "edge-1",
            "base_power_polynomial_w": [10.0],
            "dynamic_power_polynomial_w": [0.0],
            "idle_power_w": 0.0,
            "communication_energy_j_per_mb": 0.0,
            "memory_energy_j_per_mb": 0.0,
            "quantization_energy_j_per_gflop": 0.0,
            "kv_cache_mb_per_generated_token": 0.0,
        }

        def replication(service_time):
            return {
                "tasks": [{
                    "task_id": f"task-{service_time}",
                    "task_data_mb": 0.0,
                    "prompt_tokens": 0,
                    "generated_tokens": 0,
                    "node_executions": [{
                        "node_id": "edge-1",
                        "service_time_s": service_time,
                        "timeslot_duration_s": service_time,
                        "utilization": 0.0,
                    }],
                    "layers": [],
                }]
            }

        result = generate_curve({
            "evaluation_window_seconds": 10.0,
            "energy_model": {"node_profiles": [node_profile]},
            "device_counts": [{
                "number_of_devices": 2,
                "replications": [replication(1.0), replication(2.0)],
            }],
        })
        measurement = result["power_measurements"]["2_devices"]

        self.assertEqual(measurement["replication_total_energy_j"], [10.0, 20.0])
        self.assertEqual(measurement["statistics"]["mean_power_w"], 1.5)
        self.assertTrue(math.isclose(
            measurement["statistics"]["std_power_w"], math.sqrt(50.0) / 10.0
        ))

    def test_layer_assignment_requires_matching_execution_state(self):
        calculator = SystemEnergyCalculator([
            profile("edge-1"),
            profile("cloud-1"),
        ])
        task = TaskEnergyState(
            task_id="task-4",
            task_data_mb=0.0,
            prompt_tokens=0,
            generated_tokens=0,
            node_executions=[NodeExecution("edge-1", 0.0, 0.0, 0.0)],
            layers=[LayerEnergyState(0, "cloud-1", 1.0, 1.0, 1.0)],
        )

        with self.assertRaisesRegex(ValueError, "without execution state"):
            calculator.calculate_task(task)

    def test_curve_generator_rejects_duplicate_device_counts(self):
        with self.assertRaisesRegex(ValueError, "duplicate device count"):
            generate_curve({
                "evaluation_window_seconds": 10.0,
                "device_counts": [
                    {"number_of_devices": 2, "replications": [{}]},
                    {"number_of_devices": 2, "replications": [{}]},
                ],
            })


if __name__ == "__main__":
    unittest.main()
