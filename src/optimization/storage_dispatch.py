"""基于 SciPy/HiGHS 的储能混合整数线性调度。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from src.network.timeseries import run_timeseries_power_flow
from src.pv.model import PVInstallation
from src.storage.model import StorageConfig, StorageDispatch, validate_dispatch


@dataclass(frozen=True)
class OptimizationWeights:
    """统一换算为目标函数中的人民币成本或惩罚系数。"""

    import_cost_multiplier: float = 1.0
    curtailment_penalty_cny_per_mwh: float = 800.0
    storage_throughput_cny_per_mwh: float = 40.0
    reverse_flow_penalty_cny_per_mwh: float = 200.0
    voltage_proxy_penalty_cny_per_mwh: float = 120.0
    loss_proxy_penalty_cny_per_mw2h: float = 20.0
    low_voltage_import_threshold_mw: float = 3.0
    high_voltage_export_threshold_mw: float = 0.5
    charging_voltage_guard_pu: float = 0.955

    def __post_init__(self) -> None:
        values = (
            self.import_cost_multiplier,
            self.curtailment_penalty_cny_per_mwh,
            self.storage_throughput_cny_per_mwh,
            self.reverse_flow_penalty_cny_per_mwh,
            self.voltage_proxy_penalty_cny_per_mwh,
            self.loss_proxy_penalty_cny_per_mw2h,
            self.low_voltage_import_threshold_mw,
            self.high_voltage_export_threshold_mw,
            self.charging_voltage_guard_pu,
        )
        if any(value < 0 for value in values):
            raise ValueError("优化权重和代理阈值不能为负数。")


@dataclass(frozen=True)
class ObjectiveBreakdown:
    purchase_cost_cny: float
    curtailment_penalty_cny: float
    storage_throughput_cost_cny: float
    reverse_flow_penalty_cny: float
    voltage_proxy_penalty_cny: float
    loss_proxy_penalty_cny: float
    total_objective_cny: float


@dataclass(frozen=True)
class OptimizedDispatchResult:
    dispatch: StorageDispatch
    pv_curtailment_mw: np.ndarray
    grid_import_mw: np.ndarray
    grid_export_mw: np.ndarray
    objective: ObjectiveBreakdown
    solver_message: str
    mip_gap: float
    fixed_loss_forecast_mw: np.ndarray


@dataclass(frozen=True)
class _VariableIndex:
    charge: slice
    discharge: slice
    energy: slice
    mode: slice
    grid_import: slice
    grid_export: slice
    curtailment: slice
    voltage_low: slice
    voltage_high: slice
    loss_segments: slice
    size: int


def optimize_storage_dispatch(
    config: StorageConfig,
    profiles: pd.DataFrame,
    installations: tuple[PVInstallation, ...],
    weights: OptimizationWeights | None = None,
) -> OptimizedDispatchResult:
    """求解24小时储能MILP。

    购电、弃光、储能吞吐使用物理量直接计价；电压和网损使用主网功率的
    分段线性代理量。求解后必须另行运行 AC 潮流复核实际电压与网损。
    """

    active_weights = weights or OptimizationWeights()
    _validate_profiles(profiles)
    if config.bus_id < 0:
        raise ValueError("储能节点无效。")
    horizon = 24
    index = _build_index(horizon, segment_count=4)
    pv_capacity_mw = sum(item.rated_mw for item in installations)
    pv_available = pv_capacity_mw * profiles.pv_factor.to_numpy(dtype=float)
    load = 3.715 * profiles.load_factor.to_numpy(dtype=float)

    # 固定网损来自相同PV场景的无储能AC潮流，仅作为MILP功率平衡预测量。
    base_ac = run_timeseries_power_flow(profiles, installations)
    fixed_losses = base_ac.system.active_loss_mw.to_numpy(dtype=float)

    lower = np.zeros(index.size)
    upper = np.full(index.size, np.inf)
    upper[index.charge] = config.rated_power_mw
    upper[index.discharge] = config.rated_power_mw
    lower[index.energy] = config.minimum_energy_mwh
    upper[index.energy] = config.maximum_energy_mwh
    upper[index.mode] = 1.0
    upper[index.grid_import] = 10.0
    upper[index.grid_export] = 10.0
    upper[index.curtailment] = pv_available
    upper[index.voltage_low] = 10.0
    upper[index.voltage_high] = 10.0
    segment_widths = np.array([1.0, 1.0, 1.0, 7.0])
    upper[index.loss_segments] = np.tile(segment_widths, horizon)
    # AC信息驱动的工程修正：基准最低电压缺少安全裕度时禁止储能继续充电。
    charge_allowed = (
        base_ac.system.min_voltage_pu.to_numpy(dtype=float)
        >= active_weights.charging_voltage_guard_pu
    )
    upper[index.charge] = np.where(
        charge_allowed, config.rated_power_mw, 0.0
    )

    integrality = np.zeros(index.size, dtype=int)
    integrality[index.mode] = 1
    objective = np.zeros(index.size)
    dt = config.time_step_hours
    objective[index.charge] = active_weights.storage_throughput_cny_per_mwh * dt
    objective[index.discharge] = active_weights.storage_throughput_cny_per_mwh * dt
    objective[index.grid_import] = (
        profiles.price_cny_per_kwh.to_numpy(dtype=float)
        * 1000
        * dt
        * active_weights.import_cost_multiplier
    )
    objective[index.grid_export] = active_weights.reverse_flow_penalty_cny_per_mwh * dt
    objective[index.curtailment] = active_weights.curtailment_penalty_cny_per_mwh * dt
    objective[index.voltage_low] = active_weights.voltage_proxy_penalty_cny_per_mwh * dt
    objective[index.voltage_high] = active_weights.voltage_proxy_penalty_cny_per_mwh * dt
    segment_slopes = np.array([1.0, 3.0, 5.0, 7.0])
    objective[index.loss_segments] = np.tile(
        segment_slopes * active_weights.loss_proxy_penalty_cny_per_mw2h * dt,
        horizon,
    )

    rows: list[np.ndarray] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []

    def add(coefficients: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(index.size)
        for variable, coefficient in coefficients.items():
            row[variable] = coefficient
        rows.append(row)
        lower_bounds.append(low)
        upper_bounds.append(high)

    charge_ids = np.arange(index.charge.start, index.charge.stop)
    discharge_ids = np.arange(index.discharge.start, index.discharge.stop)
    energy_ids = np.arange(index.energy.start, index.energy.stop)
    mode_ids = np.arange(index.mode.start, index.mode.stop)
    import_ids = np.arange(index.grid_import.start, index.grid_import.stop)
    export_ids = np.arange(index.grid_export.start, index.grid_export.stop)
    curtail_ids = np.arange(index.curtailment.start, index.curtailment.stop)
    voltage_low_ids = np.arange(index.voltage_low.start, index.voltage_low.stop)
    voltage_high_ids = np.arange(index.voltage_high.start, index.voltage_high.stop)
    segment_ids = np.arange(index.loss_segments.start, index.loss_segments.stop).reshape(horizon, 4)

    add({int(energy_ids[0]): 1.0}, config.initial_energy_mwh, config.initial_energy_mwh)
    add({int(energy_ids[-1]): 1.0}, config.terminal_energy_mwh, config.terminal_energy_mwh)
    for hour in range(horizon):
        add(
            {
                int(energy_ids[hour + 1]): 1.0,
                int(energy_ids[hour]): -1.0,
                int(charge_ids[hour]): -config.charge_efficiency * dt,
                int(discharge_ids[hour]): dt / config.discharge_efficiency,
            },
            0.0,
            0.0,
        )
        add(
            {
                int(charge_ids[hour]): 1.0,
                int(mode_ids[hour]): -config.rated_power_mw,
            },
            -np.inf,
            0.0,
        )
        add(
            {
                int(discharge_ids[hour]): 1.0,
                int(mode_ids[hour]): config.rated_power_mw,
            },
            -np.inf,
            config.rated_power_mw,
        )
        balance_rhs = load[hour] + fixed_losses[hour] - pv_available[hour]
        add(
            {
                int(charge_ids[hour]): -1.0,
                int(discharge_ids[hour]): 1.0,
                int(import_ids[hour]): 1.0,
                int(export_ids[hour]): -1.0,
                int(curtail_ids[hour]): -1.0,
            },
            balance_rhs,
            balance_rhs,
        )
        add(
            {
                int(voltage_low_ids[hour]): 1.0,
                int(import_ids[hour]): -1.0,
            },
            -active_weights.low_voltage_import_threshold_mw,
            np.inf,
        )
        add(
            {
                int(voltage_high_ids[hour]): 1.0,
                int(export_ids[hour]): -1.0,
            },
            -active_weights.high_voltage_export_threshold_mw,
            np.inf,
        )
        segment_coefficients = {
            int(segment_id): 1.0 for segment_id in segment_ids[hour]
        }
        segment_coefficients[int(import_ids[hour])] = -1.0
        segment_coefficients[int(export_ids[hour])] = -1.0
        add(segment_coefficients, 0.0, 0.0)

    constraints = LinearConstraint(
        np.vstack(rows),
        np.asarray(lower_bounds),
        np.asarray(upper_bounds),
    )
    solution = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=constraints,
        options={"time_limit": 60.0, "mip_rel_gap": 1e-7},
    )
    if not solution.success or solution.x is None:
        raise RuntimeError(f"储能MILP求解失败：{solution.message}")
    values = solution.x
    charge = _clean(values[index.charge])
    discharge = _clean(values[index.discharge])
    energy = _clean(values[index.energy])
    curtailment = _clean(values[index.curtailment])
    grid_import = _clean(values[index.grid_import])
    grid_export = _clean(values[index.grid_export])
    schedule = pd.DataFrame(
        {
            "hour": np.arange(horizon),
            "charge_mw": charge,
            "discharge_mw": discharge,
            "net_injection_mw": discharge - charge,
            "energy_start_mwh": energy[:-1],
            "energy_end_mwh": energy[1:],
            "soc_start": energy[:-1] / config.rated_energy_mwh,
            "soc_end": energy[1:] / config.rated_energy_mwh,
            "reason": np.where(
                charge > 1e-8,
                "milp_charge",
                np.where(discharge > 1e-8, "milp_discharge", "milp_idle"),
            ),
        }
    )
    dispatch = StorageDispatch(schedule, "milp_optimized")
    validate_dispatch(dispatch, config, tolerance=1e-6)

    purchase = float(objective[index.grid_import] @ grid_import)
    curtail_cost = float(objective[index.curtailment] @ curtailment)
    throughput = float(
        objective[index.charge] @ charge + objective[index.discharge] @ discharge
    )
    reverse = float(objective[index.grid_export] @ grid_export)
    voltage = float(
        objective[index.voltage_low] @ values[index.voltage_low]
        + objective[index.voltage_high] @ values[index.voltage_high]
    )
    loss = float(objective[index.loss_segments] @ values[index.loss_segments])
    breakdown = ObjectiveBreakdown(
        purchase,
        curtail_cost,
        throughput,
        reverse,
        voltage,
        loss,
        purchase + curtail_cost + throughput + reverse + voltage + loss,
    )
    return OptimizedDispatchResult(
        dispatch=dispatch,
        pv_curtailment_mw=curtailment,
        grid_import_mw=grid_import,
        grid_export_mw=grid_export,
        objective=breakdown,
        solver_message=str(solution.message),
        mip_gap=float(getattr(solution, "mip_gap", 0.0)),
        fixed_loss_forecast_mw=fixed_losses,
    )


def _build_index(horizon: int, segment_count: int) -> _VariableIndex:
    offset = 0

    def take(length: int) -> slice:
        nonlocal offset
        result = slice(offset, offset + length)
        offset += length
        return result

    charge = take(horizon)
    discharge = take(horizon)
    energy = take(horizon + 1)
    mode = take(horizon)
    grid_import = take(horizon)
    grid_export = take(horizon)
    curtailment = take(horizon)
    voltage_low = take(horizon)
    voltage_high = take(horizon)
    loss_segments = take(horizon * segment_count)
    return _VariableIndex(
        charge,
        discharge,
        energy,
        mode,
        grid_import,
        grid_export,
        curtailment,
        voltage_low,
        voltage_high,
        loss_segments,
        offset,
    )


def _clean(values: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result[np.abs(result) < tolerance] = 0.0
    return result


def _validate_profiles(profiles: pd.DataFrame) -> None:
    required = {"hour", "load_factor", "pv_factor", "price_cny_per_kwh"}
    missing = required - set(profiles.columns)
    if missing:
        raise ValueError(f"优化输入曲线缺少列：{sorted(missing)}")
    if profiles.hour.tolist() != list(range(24)):
        raise ValueError("优化输入必须包含按顺序排列的0～23时。")
