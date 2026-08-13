#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence


def _require_non_negative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _evaluate_polynomial(coefficients: Sequence[float], utilization: float) -> float:
    return sum(coefficient * utilization**degree
               for degree, coefficient in enumerate(coefficients))


@dataclass(frozen=True)
class NodeEnergyProfile:

    node_id: str
    base_power_polynomial_w: List[float]
    dynamic_power_polynomial_w: List[float]
    idle_power_w: float
    communication_energy_j_per_mb: float
    memory_energy_j_per_mb: float
    quantization_energy_j_per_gflop: float
    kv_cache_mb_per_generated_token: float

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must not be empty")
        if not self.base_power_polynomial_w:
            raise ValueError("base_power_polynomial_w must not be empty")
        if not self.dynamic_power_polynomial_w:
            raise ValueError("dynamic_power_polynomial_w must not be empty")
        for name in (
            "idle_power_w",
            "communication_energy_j_per_mb",
            "memory_energy_j_per_mb",
            "quantization_energy_j_per_gflop",
            "kv_cache_mb_per_generated_token",
        ):
            _require_non_negative(name, getattr(self, name))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NodeEnergyProfile":
        return cls(**dict(data))

    def base_power_w(self, utilization: float) -> float:
        power = _evaluate_polynomial(self.base_power_polynomial_w, utilization)
        _require_non_negative("base power", power)
        return power

    def dynamic_power_w(self, utilization: float) -> float:
        power = _evaluate_polynomial(self.dynamic_power_polynomial_w, utilization)
        _require_non_negative("dynamic power", power)
        return power


@dataclass(frozen=True)
class NodeExecution:

    node_id: str
    service_time_s: float
    timeslot_duration_s: float
    utilization: float

    def __post_init__(self) -> None:
        _require_non_negative("service_time_s", self.service_time_s)
        _require_non_negative("timeslot_duration_s", self.timeslot_duration_s)
        if not 0 <= self.utilization <= 1:
            raise ValueError(f"utilization must be in [0, 1], got {self.utilization}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NodeExecution":
        return cls(**dict(data))


@dataclass(frozen=True)
class LayerEnergyState:

    layer_id: int
    node_id: str
    compute_demand_gflop: float
    quantized_memory_mb: float
    quantization_factor: float
    activation_to_next_mb: float = 0.0
    kv_to_next_mb: float = 0.0

    def __post_init__(self) -> None:
        _require_non_negative("compute_demand_gflop", self.compute_demand_gflop)
        _require_non_negative("quantized_memory_mb", self.quantized_memory_mb)
        _require_non_negative("activation_to_next_mb", self.activation_to_next_mb)
        _require_non_negative("kv_to_next_mb", self.kv_to_next_mb)
        if not 0 < self.quantization_factor <= 1:
            raise ValueError(
                "quantization_factor must be in (0, 1], "
                f"got {self.quantization_factor}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LayerEnergyState":
        return cls(**dict(data))


@dataclass(frozen=True)
class TaskEnergyState:

    task_id: str
    task_data_mb: float
    prompt_tokens: int
    generated_tokens: int
    node_executions: List[NodeExecution] = field(default_factory=list)
    layers: List[LayerEnergyState] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ValueError("task_id must not be empty")
        _require_non_negative("task_data_mb", self.task_data_mb)
        _require_non_negative("prompt_tokens", self.prompt_tokens)
        _require_non_negative("generated_tokens", self.generated_tokens)
        if not self.node_executions:
            raise ValueError("node_executions must not be empty")
        if len({layer.layer_id for layer in self.layers}) != len(self.layers):
            raise ValueError(f"task {self.task_id} contains duplicate layer_id values")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskEnergyState":
        values = dict(data)
        values["node_executions"] = [
            NodeExecution.from_dict(item) for item in values.get("node_executions", [])
        ]
        values["layers"] = [
            LayerEnergyState.from_dict(item) for item in values.get("layers", [])
        ]
        return cls(**values)


@dataclass(frozen=True)
class EnergyBreakdown:
    computational_energy_j: float = 0.0
    communication_energy_j: float = 0.0
    idle_energy_j: float = 0.0
    memory_energy_j: float = 0.0
    quantization_energy_j: float = 0.0

    @property
    def total_energy_j(self) -> float:
        return (
            self.computational_energy_j
            + self.communication_energy_j
            + self.idle_energy_j
            + self.memory_energy_j
            + self.quantization_energy_j
        )

    def __add__(self, other: "EnergyBreakdown") -> "EnergyBreakdown":
        return EnergyBreakdown(
            computational_energy_j=(
                self.computational_energy_j + other.computational_energy_j
            ),
            communication_energy_j=(
                self.communication_energy_j + other.communication_energy_j
            ),
            idle_energy_j=self.idle_energy_j + other.idle_energy_j,
            memory_energy_j=self.memory_energy_j + other.memory_energy_j,
            quantization_energy_j=(
                self.quantization_energy_j + other.quantization_energy_j
            ),
        )

    def to_dict(self) -> Dict[str, float]:
        result = asdict(self)
        result["total_energy_j"] = self.total_energy_j
        return result


class SystemEnergyCalculator:

    MODEL_ID = "five_component_v1"

    def __init__(self, node_profiles: Iterable[NodeEnergyProfile]):
        self.node_profiles = {profile.node_id: profile for profile in node_profiles}
        if not self.node_profiles:
            raise ValueError("at least one node energy profile is required")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "SystemEnergyCalculator":
        profiles = [
            NodeEnergyProfile.from_dict(item)
            for item in config.get("node_profiles", [])
        ]
        return cls(profiles)

    def calculate_task(self, task: TaskEnergyState) -> Dict[str, Any]:
        ordered_layers = sorted(task.layers, key=lambda layer: layer.layer_id)
        executions_by_node = {item.node_id: item for item in task.node_executions}
        if len(executions_by_node) != len(task.node_executions):
            raise ValueError(f"task {task.task_id} contains duplicate node executions")

        unknown_nodes = (
            set(executions_by_node)
            | {layer.node_id for layer in ordered_layers}
        ) - set(self.node_profiles)
        if unknown_nodes:
            raise ValueError(f"missing energy profiles for nodes: {sorted(unknown_nodes)}")
        unexecuted_layer_nodes = {
            layer.node_id for layer in ordered_layers
        } - set(executions_by_node)
        if unexecuted_layer_nodes:
            raise ValueError(
                "layers are assigned to nodes without execution state: "
                f"{sorted(unexecuted_layer_nodes)}"
            )

        per_node: Dict[str, Dict[str, float]] = {}
        task_total = EnergyBreakdown()

        for node_id, execution in executions_by_node.items():
            profile = self.node_profiles[node_id]
            layers_on_node = [layer for layer in ordered_layers if layer.node_id == node_id]

            base_power = profile.base_power_w(execution.utilization)
            dynamic_power = profile.dynamic_power_w(execution.utilization)
            computational = (
                base_power + dynamic_power * execution.service_time_s
            ) * execution.service_time_s

            inter_layer_mb = 0.0
            for current_layer, next_layer in zip(ordered_layers, ordered_layers[1:]):
                if current_layer.node_id == node_id and next_layer.node_id != node_id:
                    inter_layer_mb += (
                        task.prompt_tokens * current_layer.activation_to_next_mb
                        + task.generated_tokens
                        * (
                            current_layer.activation_to_next_mb
                            + current_layer.kv_to_next_mb
                        )
                    )
            communication = profile.communication_energy_j_per_mb * (
                task.task_data_mb + inter_layer_mb
            )

            idle = profile.idle_power_w * max(
                0.0, execution.timeslot_duration_s - execution.service_time_s
            )
            memory_mb = (
                sum(layer.quantized_memory_mb for layer in layers_on_node)
                + task.generated_tokens * profile.kv_cache_mb_per_generated_token
            )
            memory = profile.memory_energy_j_per_mb * memory_mb
            quantization = profile.quantization_energy_j_per_gflop * sum(
                (1.0 - layer.quantization_factor) * layer.compute_demand_gflop
                for layer in layers_on_node
            )

            breakdown = EnergyBreakdown(
                computational_energy_j=computational,
                communication_energy_j=communication,
                idle_energy_j=idle,
                memory_energy_j=memory,
                quantization_energy_j=quantization,
            )
            per_node[node_id] = breakdown.to_dict()
            task_total = task_total + breakdown

        return {
            "task_id": task.task_id,
            "per_node": per_node,
            "total": task_total.to_dict(),
        }

    def calculate_system(self, tasks: Iterable[TaskEnergyState]) -> Dict[str, Any]:
        task_results = [self.calculate_task(task) for task in tasks]
        system_total = EnergyBreakdown()
        for task_result in task_results:
            total = task_result["total"]
            system_total = system_total + EnergyBreakdown(
                computational_energy_j=total["computational_energy_j"],
                communication_energy_j=total["communication_energy_j"],
                idle_energy_j=total["idle_energy_j"],
                memory_energy_j=total["memory_energy_j"],
                quantization_energy_j=total["quantization_energy_j"],
            )

        return {
            "energy_model": self.MODEL_ID,
            "equations": {
                "task_total": "E_comp + E_comm + E_idle + E_mem + E_quant",
                "system_total": "sum_n sum_j E_total(j,n)",
            },
            "node_profiles": [
                asdict(profile) for profile in self.node_profiles.values()
            ],
            "tasks": task_results,
            "system_total": system_total.to_dict(),
        }
