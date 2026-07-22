"""运行阶段 7 选址定容与多场景分析。"""

from __future__ import annotations

from pathlib import Path

from src.optimization.siting_sizing import (
    grid_search_siting_sizing,
    recommended_configuration,
)
from src.optimization.storage_dispatch import optimize_storage_dispatch
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.scenarios.evaluation import evaluate_dispatch_scenarios
from src.scenarios.generator import generate_scenarios
from src.storage.model import StorageConfig


def main() -> None:
    profiles = load_synthetic_profiles()
    pv = default_pv_installations()
    siting = grid_search_siting_sizing(
        profiles,
        pv,
        candidate_buses=[17, 24, 32],
        power_options_mw=[0.25, 0.50],
        energy_options_mwh=[0.50, 1.00],
    )
    recommendation = recommended_configuration(siting)
    config = StorageConfig(
        bus_id=int(recommendation.bus_id),
        rated_power_mw=float(recommendation.rated_power_mw),
        rated_energy_mwh=float(recommendation.rated_energy_mwh),
    )
    optimized = optimize_storage_dispatch(config, profiles, pv)
    scenarios = evaluate_dispatch_scenarios(
        generate_scenarios(profiles, seed=2026),
        config,
        optimized.dispatch,
        pv,
        optimized.pv_curtailment_mw,
    )
    output = Path("outputs/stage7")
    output.mkdir(parents=True, exist_ok=True)
    siting.to_csv(output / "siting_sizing_grid.csv", index=False)
    recommendation.to_frame(name="value").to_csv(
        output / "recommended_configuration.csv"
    )
    scenarios.to_csv(output / "scenario_robustness.csv", index=False)
    print("选址定容结果（按推荐顺序）")
    print(siting.to_string(index=False))
    print("\n推荐配置")
    print(recommendation.to_string())
    print("\n场景鲁棒性")
    print(scenarios.to_string(index=False))
    print(f"\n结果已导出到 {output.resolve()}")


if __name__ == "__main__":
    main()

