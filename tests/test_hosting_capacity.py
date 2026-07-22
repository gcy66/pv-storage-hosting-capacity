import pytest

from src.optimization.hosting_capacity import (
    HostingCapacityConstraints,
    compare_candidate_buses,
    evaluate_capacity,
    search_hosting_capacity,
)
from src.pv.profiles import load_synthetic_profiles


@pytest.fixture(scope="module")
def profiles():
    return load_synthetic_profiles()


def test_absolute_voltage_mode_reports_infeasible_base_case(profiles) -> None:
    result = search_hosting_capacity(
        [17],
        profiles,
        HostingCapacityConstraints(
            voltage_mode="absolute",
            proxy_loading_limit_percent=None,
            reverse_flow_limit_mw=None,
        ),
        initial_step_mw=1.0,
        capacity_tolerance_mw=0.1,
        maximum_capacity_mw=2.0,
    )

    assert not result.base_case_feasible
    assert result.maximum_feasible_capacity_mw == 0
    assert result.stop_reason == "base_case_infeasible"
    assert result.limiting_violations[0].constraint == "voltage_lower"


def test_relative_base_case_is_feasible(profiles) -> None:
    constraints = HostingCapacityConstraints(
        voltage_mode="baseline_relative",
        proxy_loading_limit_percent=100.0,
        reverse_flow_limit_mw=0.5,
    )
    evaluation = evaluate_capacity(0.0, [17], profiles, constraints)

    assert evaluation.feasible
    assert evaluation.violations == ()


def test_binary_search_returns_valid_bracket(profiles) -> None:
    result = search_hosting_capacity(
        [17, 24, 32],
        profiles,
        HostingCapacityConstraints(
            voltage_mode="baseline_relative",
            proxy_loading_limit_percent=100.0,
            reverse_flow_limit_mw=0.5,
        ),
        distribution_weights=[1.2, 1.0, 0.8],
        initial_step_mw=0.5,
        capacity_tolerance_mw=0.05,
        maximum_capacity_mw=5.0,
    )

    assert result.base_case_feasible
    assert result.feasible_evaluation is not None
    assert result.feasible_evaluation.feasible
    assert result.infeasible_evaluation is not None
    assert not result.infeasible_evaluation.feasible
    assert (
        result.infeasible_upper_bound_mw - result.maximum_feasible_capacity_mw
        <= 0.05
    )
    assert result.limiting_violations


def test_candidate_comparison_has_traceable_limit(profiles) -> None:
    table = compare_candidate_buses(
        [17, 32],
        profiles,
        HostingCapacityConstraints(
            voltage_mode="baseline_relative",
            proxy_loading_limit_percent=100.0,
            reverse_flow_limit_mw=0.5,
        ),
        initial_step_mw=1.0,
        capacity_tolerance_mw=0.1,
        maximum_capacity_mw=5.0,
    )

    assert table.bus_id.tolist() == [17, 32]
    assert (table.hosting_capacity_mw >= 0).all()
    assert table.limiting_constraint.notna().all()
    assert table.limiting_hour.notna().all()


def test_invalid_search_inputs_are_rejected(profiles) -> None:
    with pytest.raises(ValueError):
        search_hosting_capacity([], profiles)
    with pytest.raises(ValueError):
        search_hosting_capacity([17], profiles, initial_step_mw=0)
    with pytest.raises(ValueError):
        search_hosting_capacity(
            [17, 24], profiles, distribution_weights=[1.0]
        )
