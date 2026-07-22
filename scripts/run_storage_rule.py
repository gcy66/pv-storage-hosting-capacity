"""运行阶段 5 储能规则调度实验。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.network.timeseries import run_timeseries_power_flow
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.storage.model import StorageConfig
from src.storage.rule_dispatch import build_rule_based_dispatch


def _metrics(name: str, result) -> dict[str, float | str]:
    return {
        "case": name,
        "active_loss_energy_mwh": result.summary.active_loss_energy_mwh,
        "voltage_violation_events": result.summary.voltage_violation_events,
        "reverse_flow_peak_mw": result.summary.reverse_flow_peak_mw,
        "max_proxy_loading_percent": result.summary.max_proxy_loading_percent,
        "storage_charge_energy_mwh": result.summary.storage_charge_energy_mwh,
        "storage_discharge_energy_mwh": result.summary.storage_discharge_energy_mwh,
        "storage_equivalent_cycles": result.summary.storage_equivalent_cycles,
        "terminal_soc_error": result.summary.storage_terminal_soc_error,
    }


def main() -> None:
    profiles = load_synthetic_profiles()
    pv = default_pv_installations()
    config = StorageConfig()
    dispatch = build_rule_based_dispatch(config, profiles, pv_capacity_mw=3.0)
    without = run_timeseries_power_flow(profiles, pv)
    with_storage = run_timeseries_power_flow(
        profiles,
        pv,
        storage_config=config,
        storage_dispatch=dispatch,
    )
    comparison = pd.DataFrame(
        [_metrics("without_storage", without), _metrics("rule_storage", with_storage)]
    )
    output = Path("outputs/stage5")
    output.mkdir(parents=True, exist_ok=True)
    dispatch.schedule.to_csv(output / "rule_dispatch.csv", index=False)
    with_storage.system.to_csv(output / "rule_storage_system_timeseries.csv", index=False)
    comparison.to_csv(output / "rule_storage_comparison.csv", index=False)
    print("规则调度计划")
    print(dispatch.schedule.to_string(index=False))
    print("\n方案对比")
    print(comparison.to_string(index=False))
    print(f"\n结果已导出到 {output.resolve()}")


if __name__ == "__main__":
    main()

