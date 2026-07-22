"""基于逐时 AC 潮流的光伏承载力评估。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd

from src.network.timeseries import (
    TimeSeriesResult,
    derive_proxy_line_ratings,
    run_timeseries_power_flow,
)
from src.pv.model import PVInstallation


VoltageConstraintMode = Literal["absolute", "baseline_relative"]


@dataclass(frozen=True)
class HostingCapacityConstraints:
    """承载力可行性约束。

    ``reverse_flow_limit_mw`` 表示允许向上级电网反送的最大有功；0 表示禁止
    反送。代理线路负载率可设为 ``None`` 以单独观察电压和反送约束。
    """

    voltage_minimum_pu: float = 0.95
    voltage_maximum_pu: float = 1.05
    voltage_mode: VoltageConstraintMode = "baseline_relative"
    voltage_tolerance_pu: float = 1e-5
    proxy_loading_limit_percent: float | None = 100.0
    reverse_flow_limit_mw: float | None = 0.5
    maximum_curtailment_rate: float | None = None

    def __post_init__(self) -> None:
        if self.voltage_minimum_pu <= 0:
            raise ValueError("电压下限必须大于0。")
        if self.voltage_maximum_pu <= self.voltage_minimum_pu:
            raise ValueError("电压上限必须大于下限。")
        if self.voltage_mode not in {"absolute", "baseline_relative"}:
            raise ValueError("不支持的电压约束模式。")
        if self.voltage_tolerance_pu < 0:
            raise ValueError("电压比较容差不能为负数。")
        if self.proxy_loading_limit_percent is not None and self.proxy_loading_limit_percent <= 0:
            raise ValueError("代理负载率限值必须大于0。")
        if self.reverse_flow_limit_mw is not None and self.reverse_flow_limit_mw < 0:
            raise ValueError("反向潮流限值不能为负数。")
        if self.maximum_curtailment_rate is not None and not 0 <= self.maximum_curtailment_rate <= 1:
            raise ValueError("最大弃光率必须位于 [0, 1]。")


@dataclass(frozen=True)
class ConstraintViolation:
    """一条可定位的约束违背记录。"""

    constraint: str
    hour: int
    element_type: str
    element_id: int | None
    actual: float
    limit: float
    unit: str
    message: str


@dataclass(frozen=True)
class CapacityEvaluation:
    """一个给定光伏容量的完整时序可行性结果。"""

    capacity_mw: float
    feasible: bool
    violations: tuple[ConstraintViolation, ...]
    timeseries: TimeSeriesResult


@dataclass(frozen=True)
class HostingCapacityResult:
    """步进括界和二分搜索结果。"""

    maximum_feasible_capacity_mw: float
    penetration_rate: float
    infeasible_upper_bound_mw: float | None
    capacity_tolerance_mw: float
    iterations: int
    base_case_feasible: bool
    stop_reason: str
    limiting_violations: tuple[ConstraintViolation, ...]
    feasible_evaluation: CapacityEvaluation | None
    infeasible_evaluation: CapacityEvaluation | None


def evaluate_capacity(
    capacity_mw: float,
    candidate_buses: Sequence[int],
    profiles: pd.DataFrame,
    constraints: HostingCapacityConstraints,
    *,
    distribution_weights: Sequence[float] | None = None,
    baseline: TimeSeriesResult | None = None,
    proxy_ratings_ka: pd.Series | None = None,
    power_factor: float = 1.0,
) -> CapacityEvaluation:
    """对给定总容量运行时序潮流并检查全部启用的约束。"""

    if capacity_mw < 0:
        raise ValueError("待评估光伏容量不能为负数。")
    buses, weights = _normalise_distribution(candidate_buses, distribution_weights)
    installations = tuple(
        PVInstallation(
            bus_id=bus,
            rated_mw=capacity_mw * weight,
            power_factor=power_factor,
            name=f"HC-PV-{bus}",
        )
        for bus, weight in zip(buses, weights, strict=True)
    )
    ratings = proxy_ratings_ka if proxy_ratings_ka is not None else derive_proxy_line_ratings()
    base_result = baseline
    if constraints.voltage_mode == "baseline_relative" and base_result is None:
        base_result = run_timeseries_power_flow(profiles, proxy_ratings_ka=ratings)
    result = run_timeseries_power_flow(
        profiles,
        installations,
        proxy_ratings_ka=ratings,
    )
    violations = _find_violations(result, constraints, base_result)
    return CapacityEvaluation(
        capacity_mw=capacity_mw,
        feasible=not violations,
        violations=violations,
        timeseries=result,
    )


def search_hosting_capacity(
    candidate_buses: Sequence[int],
    profiles: pd.DataFrame,
    constraints: HostingCapacityConstraints | None = None,
    *,
    distribution_weights: Sequence[float] | None = None,
    initial_step_mw: float = 0.5,
    capacity_tolerance_mw: float = 0.01,
    maximum_capacity_mw: float = 10.0,
    maximum_iterations: int = 40,
    power_factor: float = 1.0,
) -> HostingCapacityResult:
    """使用步进搜索确定不可行上界，再用二分搜索细化。

    二分搜索假设从 0 MW 起存在连续可行区间。算法先用步进点显式检查并形成
    可行/不可行括区；后续阶段若加入离散控制或弃光，应改用网格扫描验证单调性。
    """

    if initial_step_mw <= 0:
        raise ValueError("初始搜索步长必须大于0。")
    if capacity_tolerance_mw <= 0:
        raise ValueError("容量误差必须大于0。")
    if maximum_capacity_mw <= 0:
        raise ValueError("最大搜索容量必须大于0。")
    if maximum_iterations <= 0:
        raise ValueError("最大迭代次数必须大于0。")

    active_constraints = constraints or HostingCapacityConstraints()
    buses, weights = _normalise_distribution(candidate_buses, distribution_weights)
    ratings = derive_proxy_line_ratings()
    baseline = run_timeseries_power_flow(profiles, proxy_ratings_ka=ratings)

    def evaluate(value: float) -> CapacityEvaluation:
        return evaluate_capacity(
            value,
            buses,
            profiles,
            active_constraints,
            distribution_weights=weights,
            baseline=baseline,
            proxy_ratings_ka=ratings,
            power_factor=power_factor,
        )

    iterations = 1
    zero = evaluate(0.0)
    if not zero.feasible:
        return HostingCapacityResult(
            maximum_feasible_capacity_mw=0.0,
            penetration_rate=0.0,
            infeasible_upper_bound_mw=0.0,
            capacity_tolerance_mw=capacity_tolerance_mw,
            iterations=iterations,
            base_case_feasible=False,
            stop_reason="base_case_infeasible",
            limiting_violations=zero.violations,
            feasible_evaluation=None,
            infeasible_evaluation=zero,
        )

    lower = zero
    upper: CapacityEvaluation | None = None
    capacity = min(initial_step_mw, maximum_capacity_mw)
    while iterations < maximum_iterations:
        trial = evaluate(capacity)
        iterations += 1
        if trial.feasible:
            lower = trial
            if capacity >= maximum_capacity_mw:
                return _bounded_result(
                    lower,
                    None,
                    capacity_tolerance_mw,
                    iterations,
                    "maximum_search_capacity_reached",
                )
            capacity = min(capacity + initial_step_mw, maximum_capacity_mw)
        else:
            upper = trial
            break

    if upper is None:
        return _bounded_result(
            lower,
            None,
            capacity_tolerance_mw,
            iterations,
            "maximum_iterations_reached_before_bracket",
        )

    while (
        upper.capacity_mw - lower.capacity_mw > capacity_tolerance_mw
        and iterations < maximum_iterations
    ):
        midpoint = (lower.capacity_mw + upper.capacity_mw) / 2
        trial = evaluate(midpoint)
        iterations += 1
        if trial.feasible:
            lower = trial
        else:
            upper = trial

    reason = (
        "capacity_tolerance_reached"
        if upper.capacity_mw - lower.capacity_mw <= capacity_tolerance_mw
        else "maximum_iterations_reached"
    )
    return _bounded_result(
        lower,
        upper,
        capacity_tolerance_mw,
        iterations,
        reason,
    )


def compare_candidate_buses(
    candidate_buses: Iterable[int],
    profiles: pd.DataFrame,
    constraints: HostingCapacityConstraints | None = None,
    **search_options: float | int,
) -> pd.DataFrame:
    """逐个枚举候选节点并返回承载力比较表。"""

    records: list[dict[str, object]] = []
    for bus in candidate_buses:
        result = search_hosting_capacity(
            [int(bus)], profiles, constraints, **search_options
        )
        first = result.limiting_violations[0] if result.limiting_violations else None
        records.append(
            {
                "bus_id": int(bus),
                "hosting_capacity_mw": result.maximum_feasible_capacity_mw,
                "penetration_rate": result.penetration_rate,
                "upper_bound_mw": result.infeasible_upper_bound_mw,
                "limiting_constraint": first.constraint if first else None,
                "limiting_hour": first.hour if first else None,
                "limiting_element_id": first.element_id if first else None,
                "stop_reason": result.stop_reason,
            }
        )
    return pd.DataFrame(records)


def _find_violations(
    result: TimeSeriesResult,
    constraints: HostingCapacityConstraints,
    baseline: TimeSeriesResult | None,
) -> tuple[ConstraintViolation, ...]:
    violations: list[ConstraintViolation] = []
    buses = result.buses

    if constraints.voltage_mode == "absolute":
        low_threshold = pd.Series(
            constraints.voltage_minimum_pu - constraints.voltage_tolerance_pu,
            index=buses.index,
        )
        high_threshold = pd.Series(
            constraints.voltage_maximum_pu + constraints.voltage_tolerance_pu,
            index=buses.index,
        )
    else:
        if baseline is None:
            raise ValueError("相对基准电压约束需要无光伏基准结果。")
        reference = baseline.buses[["hour", "bus_id", "vm_pu"]].rename(
            columns={"vm_pu": "baseline_vm_pu"}
        )
        aligned = buses[["hour", "bus_id", "vm_pu"]].merge(
            reference, on=["hour", "bus_id"], validate="one_to_one"
        )
        low_threshold = (
            np.minimum(aligned.baseline_vm_pu, constraints.voltage_minimum_pu)
            - constraints.voltage_tolerance_pu
        )
        high_threshold = (
            np.maximum(aligned.baseline_vm_pu, constraints.voltage_maximum_pu)
            + constraints.voltage_tolerance_pu
        )

    for index in buses.index[buses.vm_pu.to_numpy() < np.asarray(low_threshold)]:
        row = buses.loc[index]
        limit = float(np.asarray(low_threshold)[index])
        violations.append(
            ConstraintViolation(
                "voltage_lower",
                int(row.hour),
                "bus",
                int(row.bus_id),
                float(row.vm_pu),
                limit,
                "p.u.",
                f"{int(row.hour)}时节点{int(row.bus_id)}电压低于允许下界",
            )
        )
    for index in buses.index[buses.vm_pu.to_numpy() > np.asarray(high_threshold)]:
        row = buses.loc[index]
        limit = float(np.asarray(high_threshold)[index])
        violations.append(
            ConstraintViolation(
                "voltage_upper",
                int(row.hour),
                "bus",
                int(row.bus_id),
                float(row.vm_pu),
                limit,
                "p.u.",
                f"{int(row.hour)}时节点{int(row.bus_id)}电压超过允许上界",
            )
        )

    if constraints.proxy_loading_limit_percent is not None:
        overloaded = result.branches[
            result.branches.proxy_loading_percent
            > constraints.proxy_loading_limit_percent + 1e-8
        ]
        for row in overloaded.itertuples(index=False):
            violations.append(
                ConstraintViolation(
                    "proxy_thermal",
                    int(row.hour),
                    "branch",
                    int(row.branch_id),
                    float(row.proxy_loading_percent),
                    float(constraints.proxy_loading_limit_percent),
                    "%",
                    f"{int(row.hour)}时支路{int(row.branch_id)}代理负载率越限",
                )
            )

    if constraints.reverse_flow_limit_mw is not None:
        reverse_limit = constraints.reverse_flow_limit_mw
        reverse_rows = result.system[-result.system.grid_p_mw > reverse_limit + 1e-8]
        for row in reverse_rows.itertuples(index=False):
            violations.append(
                ConstraintViolation(
                    "reverse_flow",
                    int(row.hour),
                    "grid",
                    None,
                    float(-row.grid_p_mw),
                    float(reverse_limit),
                    "MW",
                    f"{int(row.hour)}时反向潮流超过允许值",
                )
            )

    if constraints.maximum_curtailment_rate is not None:
        actual = 1.0 - result.summary.pv_consumption_rate
        if actual > constraints.maximum_curtailment_rate + 1e-12:
            violations.append(
                ConstraintViolation(
                    "curtailment",
                    -1,
                    "system",
                    None,
                    actual,
                    constraints.maximum_curtailment_rate,
                    "p.u.",
                    "全天弃光率超过允许值",
                )
            )

    return tuple(
        sorted(
            violations,
            key=lambda item: (item.hour, item.constraint, item.element_id or -1),
        )
    )


def _normalise_distribution(
    candidate_buses: Sequence[int],
    distribution_weights: Sequence[float] | None,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if not candidate_buses:
        raise ValueError("至少需要一个候选光伏接入节点。")
    buses = tuple(int(bus) for bus in candidate_buses)
    if len(set(buses)) != len(buses):
        raise ValueError("候选节点不得重复。")
    if distribution_weights is None:
        weights = np.full(len(buses), 1 / len(buses), dtype=float)
    else:
        weights = np.asarray(distribution_weights, dtype=float)
        if len(weights) != len(buses):
            raise ValueError("容量分配权重数量必须与候选节点数量一致。")
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("容量分配权重必须为非负有限数且总和大于0。")
        weights = weights / weights.sum()
    return buses, tuple(float(value) for value in weights)


def _bounded_result(
    lower: CapacityEvaluation,
    upper: CapacityEvaluation | None,
    tolerance: float,
    iterations: int,
    reason: str,
) -> HostingCapacityResult:
    first_violations = upper.violations if upper is not None else ()
    return HostingCapacityResult(
        maximum_feasible_capacity_mw=lower.capacity_mw,
        penetration_rate=lower.capacity_mw / lower.timeseries.summary.peak_load_mw,
        infeasible_upper_bound_mw=upper.capacity_mw if upper is not None else None,
        capacity_tolerance_mw=tolerance,
        iterations=iterations,
        base_case_feasible=True,
        stop_reason=reason,
        limiting_violations=first_violations,
        feasible_evaluation=lower,
        infeasible_evaluation=upper,
    )
