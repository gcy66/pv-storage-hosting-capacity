"""储能候选节点、功率和容量的透明网格搜索。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from src.network.timeseries import run_timeseries_power_flow
from src.optimization.storage_dispatch import optimize_storage_dispatch
from src.pv.model import PVInstallation
from src.storage.model import StorageConfig


@dataclass(frozen=True)
class InvestmentAssumptions:
    """教学用投资假设，不是供应商报价。"""

    power_cost_cny_per_kw: float = 800.0
    energy_cost_cny_per_kwh: float = 1200.0
    lifetime_years: float = 10.0
    storage_throughput_cny_per_mwh: float = 40.0
    curtailment_penalty_cny_per_mwh: float = 800.0

    def __post_init__(self) -> None:
        if any(
            value < 0
            for value in (
                self.power_cost_cny_per_kw,
                self.energy_cost_cny_per_kwh,
                self.storage_throughput_cny_per_mwh,
                self.curtailment_penalty_cny_per_mwh,
            )
        ):
            raise ValueError("成本假设不能为负数。")
        if self.lifetime_years <= 0:
            raise ValueError("储能寿命必须大于0。")


def grid_search_siting_sizing(
    profiles: pd.DataFrame,
    installations: tuple[PVInstallation, ...],
    candidate_buses: Iterable[int],
    power_options_mw: Iterable[float],
    energy_options_mwh: Iterable[float],
    assumptions: InvestmentAssumptions | None = None,
) -> pd.DataFrame:
    """枚举位置、功率和容量，优化调度后逐一执行AC复核。"""

    buses = tuple(int(bus) for bus in candidate_buses)
    powers = tuple(float(value) for value in power_options_mw)
    energies = tuple(float(value) for value in energy_options_mwh)
    if not buses or not powers or not energies:
        raise ValueError("候选节点、功率和容量列表均不能为空。")
    if len(set(buses)) != len(buses):
        raise ValueError("候选储能节点不得重复。")
    if any(value <= 0 for value in powers + energies):
        raise ValueError("储能功率和容量候选值必须大于0。")
    active_assumptions = assumptions or InvestmentAssumptions()

    baseline = run_timeseries_power_flow(profiles, installations)
    baseline_purchase_cost = _purchase_cost(baseline.system, profiles)
    records: list[dict[str, float | int | bool]] = []
    for power_mw in powers:
        for energy_mwh in energies:
            template_config = StorageConfig(
                bus_id=buses[0],
                rated_power_mw=power_mw,
                rated_energy_mwh=energy_mwh,
            )
            optimized = optimize_storage_dispatch(
                template_config, profiles, installations
            )
            for bus in buses:
                config = StorageConfig(
                    bus_id=bus,
                    rated_power_mw=power_mw,
                    rated_energy_mwh=energy_mwh,
                )
                result = run_timeseries_power_flow(
                    profiles,
                    installations,
                    storage_config=config,
                    storage_dispatch=optimized.dispatch,
                    pv_curtailment_mw=optimized.pv_curtailment_mw,
                )
                purchase_cost = _purchase_cost(result.system, profiles)
                curtailment = float(
                    (result.system.pv_available_mw - result.system.pv_used_mw).sum()
                )
                throughput = float(
                    result.system.storage_charge_mw.sum()
                    + result.system.storage_discharge_mw.sum()
                )
                operating_cost = (
                    purchase_cost
                    + active_assumptions.curtailment_penalty_cny_per_mwh
                    * curtailment
                    + active_assumptions.storage_throughput_cny_per_mwh
                    * throughput
                )
                relative_voltage_violations = _relative_voltage_violations(
                    baseline.buses.vm_pu.to_numpy(), result.buses.vm_pu.to_numpy()
                )
                reverse_violations = int(
                    (-result.system.grid_p_mw > 0.5 + 1e-8).sum()
                )
                investment = (
                    power_mw * 1000 * active_assumptions.power_cost_cny_per_kw
                    + energy_mwh
                    * 1000
                    * active_assumptions.energy_cost_cny_per_kwh
                )
                daily_capital_cost = investment / (
                    active_assumptions.lifetime_years * 365
                )
                operating_saving = baseline_purchase_cost - operating_cost
                records.append(
                    {
                        "bus_id": bus,
                        "rated_power_mw": power_mw,
                        "rated_energy_mwh": energy_mwh,
                        "purchase_cost_cny": purchase_cost,
                        "operating_cost_cny": operating_cost,
                        "operating_saving_cny_per_day": operating_saving,
                        "investment_cost_cny": investment,
                        "daily_capital_cost_cny": daily_capital_cost,
                        "net_daily_value_cny": operating_saving
                        - daily_capital_cost,
                        "active_loss_energy_mwh": result.summary.active_loss_energy_mwh,
                        "voltage_violation_events": result.summary.voltage_violation_events,
                        "relative_voltage_violations": relative_voltage_violations,
                        "reverse_flow_peak_mw": result.summary.reverse_flow_peak_mw,
                        "reverse_flow_violations": reverse_violations,
                        "max_proxy_loading_percent": result.summary.max_proxy_loading_percent,
                        "equivalent_cycles": result.summary.storage_equivalent_cycles,
                        "ac_feasible": relative_voltage_violations == 0
                        and reverse_violations == 0,
                    }
                )
    table = pd.DataFrame(records)
    return table.sort_values(
        ["ac_feasible", "net_daily_value_cny", "active_loss_energy_mwh"],
        ascending=[False, False, True],
        ignore_index=True,
    )


def recommended_configuration(results: pd.DataFrame) -> pd.Series:
    """返回AC可行且净日价值最高的配置。"""

    required = {"ac_feasible", "net_daily_value_cny"}
    if not required.issubset(results.columns) or results.empty:
        raise ValueError("选址定容结果表无效或为空。")
    feasible = results[results.ac_feasible]
    if feasible.empty:
        raise RuntimeError("没有通过相对电压和反向潮流复核的储能配置。")
    return feasible.sort_values(
        ["net_daily_value_cny", "active_loss_energy_mwh"],
        ascending=[False, True],
    ).iloc[0]


def _purchase_cost(system: pd.DataFrame, profiles: pd.DataFrame) -> float:
    return float(
        system.grid_p_mw.clip(lower=0)
        .mul(profiles.price_cny_per_kwh)
        .sum()
        * 1000
    )


def _relative_voltage_violations(
    baseline_voltage: np.ndarray, actual_voltage: np.ndarray
) -> int:
    lower = np.minimum(baseline_voltage, 0.95) - 1e-5
    upper = np.maximum(baseline_voltage, 1.05) + 1e-5
    return int(((actual_voltage < lower) | (actual_voltage > upper)).sum())

