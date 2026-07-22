"""用固定调度计划评估多场景鲁棒性。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.network.timeseries import run_timeseries_power_flow
from src.pv.model import PVInstallation
from src.storage.model import StorageConfig, StorageDispatch


def evaluate_dispatch_scenarios(
    scenarios: dict[str, pd.DataFrame],
    config: StorageConfig,
    dispatch: StorageDispatch,
    installations: tuple[PVInstallation, ...],
    pv_curtailment_mw: np.ndarray | None = None,
) -> pd.DataFrame:
    """在每个实际场景中执行同一日前计划并返回AC指标。"""

    if not scenarios:
        raise ValueError("至少需要一个场景。")
    planned_curtailment = (
        np.zeros(24) if pv_curtailment_mw is None else np.asarray(pv_curtailment_mw)
    )
    if planned_curtailment.shape != (24,):
        raise ValueError("弃光计划必须包含24个时段。")
    pv_capacity = sum(item.rated_mw for item in installations)
    records: list[dict[str, float | int | str]] = []

    for name, profiles in scenarios.items():
        available = pv_capacity * profiles.pv_factor.to_numpy(dtype=float)
        actual_curtailment = np.minimum(planned_curtailment, available)
        baseline = run_timeseries_power_flow(profiles, installations)
        result = run_timeseries_power_flow(
            profiles,
            installations,
            storage_config=config,
            storage_dispatch=dispatch,
            pv_curtailment_mw=actual_curtailment,
        )
        baseline_voltage = baseline.buses.vm_pu.to_numpy()
        actual_voltage = result.buses.vm_pu.to_numpy()
        relative_low = np.minimum(baseline_voltage, 0.95) - 1e-5
        relative_high = np.maximum(baseline_voltage, 1.05) + 1e-5
        relative_voltage_violations = int(
            ((actual_voltage < relative_low) | (actual_voltage > relative_high)).sum()
        )
        reverse_violations = int((-result.system.grid_p_mw > 0.5 + 1e-8).sum())
        purchase_cost = float(
            result.system.grid_p_mw.clip(lower=0)
            .mul(profiles.price_cny_per_kwh)
            .sum()
            * 1000
        )
        curtailment_energy = float(actual_curtailment.sum())
        records.append(
            {
                "scenario": name,
                "voltage_qualification_rate": 1
                - result.summary.voltage_violation_events / (33 * 24),
                "maximum_voltage_deviation_pu": float(
                    np.abs(result.buses.vm_pu - 1.0).max()
                ),
                "active_loss_energy_mwh": result.summary.active_loss_energy_mwh,
                "curtailment_rate": (
                    curtailment_energy / result.summary.pv_available_energy_mwh
                    if result.summary.pv_available_energy_mwh > 0
                    else 0.0
                ),
                "purchase_cost_cny": purchase_cost,
                "relative_voltage_violations": relative_voltage_violations,
                "reverse_flow_violations": reverse_violations,
                "reverse_flow_peak_mw": result.summary.reverse_flow_peak_mw,
                "max_proxy_loading_percent": result.summary.max_proxy_loading_percent,
                "constraint_violation_count": relative_voltage_violations
                + reverse_violations,
            }
        )
    return pd.DataFrame(records)

