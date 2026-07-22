"""运行阶段 4 光伏承载力实验。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.optimization.hosting_capacity import (
    HostingCapacityConstraints,
    compare_candidate_buses,
    search_hosting_capacity,
)
from src.pv.profiles import load_synthetic_profiles


def _result_row(name: str, result) -> dict[str, object]:
    first = result.limiting_violations[0] if result.limiting_violations else None
    return {
        "case": name,
        "hosting_capacity_mw": result.maximum_feasible_capacity_mw,
        "penetration_rate": result.penetration_rate,
        "upper_bound_mw": result.infeasible_upper_bound_mw,
        "base_case_feasible": result.base_case_feasible,
        "stop_reason": result.stop_reason,
        "limiting_constraint": first.constraint if first else None,
        "limiting_hour": first.hour if first else None,
        "limiting_element_type": first.element_type if first else None,
        "limiting_element_id": first.element_id if first else None,
        "limiting_actual": first.actual if first else None,
        "limiting_value": first.limit if first else None,
    }


def main() -> None:
    profiles = load_synthetic_profiles()
    search_options = {
        "initial_step_mw": 0.5,
        "capacity_tolerance_mw": 0.01,
        "maximum_capacity_mw": 8.0,
    }
    absolute = search_hosting_capacity(
        [17, 24, 32],
        profiles,
        HostingCapacityConstraints(voltage_mode="absolute"),
        distribution_weights=[1.2, 1.0, 0.8],
        **search_options,
    )
    relative_no_thermal = search_hosting_capacity(
        [17, 24, 32],
        profiles,
        HostingCapacityConstraints(
            voltage_mode="baseline_relative",
            proxy_loading_limit_percent=None,
            reverse_flow_limit_mw=0.5,
        ),
        distribution_weights=[1.2, 1.0, 0.8],
        **search_options,
    )
    relative_with_proxy = search_hosting_capacity(
        [17, 24, 32],
        profiles,
        HostingCapacityConstraints(
            voltage_mode="baseline_relative",
            proxy_loading_limit_percent=100.0,
            reverse_flow_limit_mw=0.5,
        ),
        distribution_weights=[1.2, 1.0, 0.8],
        **search_options,
    )
    cases = pd.DataFrame(
        [
            _result_row("absolute", absolute),
            _result_row("relative_no_thermal", relative_no_thermal),
            _result_row("relative_with_proxy", relative_with_proxy),
        ]
    )
    candidates = compare_candidate_buses(
        [17, 24, 32],
        profiles,
        HostingCapacityConstraints(
            voltage_mode="baseline_relative",
            proxy_loading_limit_percent=100.0,
            reverse_flow_limit_mw=0.5,
        ),
        **search_options,
    )
    output = Path("outputs/stage4")
    output.mkdir(parents=True, exist_ok=True)
    cases.to_csv(output / "hosting_capacity_cases.csv", index=False)
    candidates.to_csv(output / "candidate_bus_comparison.csv", index=False)
    print("承载力口径对比")
    print(cases.to_string(index=False))
    print("\n候选节点对比")
    print(candidates.to_string(index=False))
    print(f"\n结果已导出到 {output.resolve()}")


if __name__ == "__main__":
    main()
