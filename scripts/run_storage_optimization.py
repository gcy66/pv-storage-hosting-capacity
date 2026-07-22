"""运行阶段 6 三方案对比和权重敏感性实验。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.network.timeseries import run_timeseries_power_flow
from src.optimization.storage_dispatch import (
    OptimizationWeights,
    optimize_storage_dispatch,
)
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.storage.model import StorageConfig
from src.storage.rule_dispatch import build_rule_based_dispatch


def _actual_metrics(name: str, result, profiles, throughput_cost: float = 40.0):
    purchase_cost = float(
        result.system.grid_p_mw.clip(lower=0)
        .mul(profiles.price_cny_per_kwh)
        .sum()
        * 1000
    )
    curtailment_energy = float(
        (result.system.pv_available_mw - result.system.pv_used_mw).sum()
    )
    storage_throughput = float(
        result.system.storage_charge_mw.sum()
        + result.system.storage_discharge_mw.sum()
    )
    return {
        "case": name,
        "purchase_cost_cny": purchase_cost,
        "curtailment_energy_mwh": curtailment_energy,
        "storage_throughput_mwh": storage_throughput,
        "comparison_operating_cost_cny": (
            purchase_cost + 800 * curtailment_energy + throughput_cost * storage_throughput
        ),
        "active_loss_energy_mwh": result.summary.active_loss_energy_mwh,
        "voltage_violation_events": result.summary.voltage_violation_events,
        "reverse_flow_peak_mw": result.summary.reverse_flow_peak_mw,
        "max_proxy_loading_percent": result.summary.max_proxy_loading_percent,
        "equivalent_cycles": result.summary.storage_equivalent_cycles,
    }


def main() -> None:
    profiles = load_synthetic_profiles()
    pv = default_pv_installations()
    config = StorageConfig()
    no_storage = run_timeseries_power_flow(profiles, pv)
    rule_dispatch = build_rule_based_dispatch(config, profiles, pv_capacity_mw=3.0)
    rule = run_timeseries_power_flow(
        profiles,
        pv,
        storage_config=config,
        storage_dispatch=rule_dispatch,
    )
    optimized = optimize_storage_dispatch(config, profiles, pv)
    optimized_ac = run_timeseries_power_flow(
        profiles,
        pv,
        storage_config=config,
        storage_dispatch=optimized.dispatch,
        pv_curtailment_mw=optimized.pv_curtailment_mw,
    )
    comparison = pd.DataFrame(
        [
            _actual_metrics("A_no_storage", no_storage, profiles),
            _actual_metrics("B_rule", rule, profiles),
            _actual_metrics("C_optimized", optimized_ac, profiles),
        ]
    )

    sensitivity_rows = []
    sensitivity_cases = {
        "balanced": OptimizationWeights(),
        "cost_priority": OptimizationWeights(
            reverse_flow_penalty_cny_per_mwh=50,
            voltage_proxy_penalty_cny_per_mwh=40,
            loss_proxy_penalty_cny_per_mw2h=5,
        ),
        "network_priority": OptimizationWeights(
            reverse_flow_penalty_cny_per_mwh=600,
            voltage_proxy_penalty_cny_per_mwh=400,
            loss_proxy_penalty_cny_per_mw2h=80,
        ),
    }
    for name, weights in sensitivity_cases.items():
        solution = optimize_storage_dispatch(config, profiles, pv, weights)
        sensitivity_rows.append(
            {
                "weight_case": name,
                "objective_cny": solution.objective.total_objective_cny,
                "charge_energy_mwh": solution.dispatch.schedule.charge_mw.sum(),
                "discharge_energy_mwh": solution.dispatch.schedule.discharge_mw.sum(),
                "curtailment_energy_mwh": solution.pv_curtailment_mw.sum(),
                "predicted_reverse_peak_mw": solution.grid_export_mw.max(),
                "mip_gap": solution.mip_gap,
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)

    output = Path("outputs/stage6")
    output.mkdir(parents=True, exist_ok=True)
    optimized.dispatch.schedule.assign(
        pv_curtailment_mw=optimized.pv_curtailment_mw,
        predicted_grid_import_mw=optimized.grid_import_mw,
        predicted_grid_export_mw=optimized.grid_export_mw,
    ).to_csv(output / "optimized_dispatch.csv", index=False)
    optimized_ac.system.to_csv(output / "optimized_ac_timeseries.csv", index=False)
    comparison.to_csv(output / "three_scheme_comparison.csv", index=False)
    sensitivity.to_csv(output / "weight_sensitivity.csv", index=False)
    print("三方案AC潮流复核结果")
    print(comparison.to_string(index=False))
    print("\n权重敏感性")
    print(sensitivity.to_string(index=False))
    print("\nMILP目标分解")
    print(optimized.objective)
    print(f"求解器: {optimized.solver_message}; MIP gap={optimized.mip_gap}")
    print(f"结果已导出到 {output.resolve()}")


if __name__ == "__main__":
    main()

