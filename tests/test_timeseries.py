import pytest

from src.network.timeseries import derive_proxy_line_ratings, run_timeseries_power_flow
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles


@pytest.fixture(scope="module")
def profiles():
    return load_synthetic_profiles()


@pytest.fixture(scope="module")
def no_pv_result(profiles):
    return run_timeseries_power_flow(profiles)


@pytest.fixture(scope="module")
def pv_result(profiles):
    return run_timeseries_power_flow(profiles, default_pv_installations())


def test_proxy_ratings_are_explicitly_synthetic() -> None:
    ratings = derive_proxy_line_ratings()

    assert ratings.notna().sum() == 32
    assert ratings.isna().sum() == 5
    assert (ratings.dropna() >= 0.02).all()


def test_no_pv_timeseries_dimensions_and_balance(no_pv_result) -> None:
    assert len(no_pv_result.system) == 24
    assert len(no_pv_result.buses) == 24 * 33
    assert len(no_pv_result.branches) == 24 * 37
    assert no_pv_result.summary.all_converged
    assert no_pv_result.summary.pv_available_energy_mwh == 0
    assert no_pv_result.summary.reverse_flow_hours == ()
    assert no_pv_result.summary.max_power_balance_residual_mw < 1e-6
    assert no_pv_result.summary.max_reactive_balance_residual_mvar < 1e-6


def test_pv_timeseries_energy_and_consumption(pv_result, profiles) -> None:
    expected_energy = 3.0 * profiles.pv_factor.sum()

    assert pv_result.summary.pv_capacity_mw == pytest.approx(3.0)
    assert pv_result.summary.pv_penetration_rate == pytest.approx(3.0 / 3.715)
    assert pv_result.summary.peak_load_mw == pytest.approx(3.715)
    assert pv_result.summary.pv_available_energy_mwh == pytest.approx(expected_energy)
    assert pv_result.summary.pv_consumed_energy_mwh == pytest.approx(expected_energy)
    assert pv_result.summary.pv_consumption_rate == pytest.approx(1.0)
    assert pv_result.summary.max_power_balance_residual_mw < 1e-6
    assert pv_result.summary.max_reactive_balance_residual_mvar < 1e-6


def test_pv_changes_noon_operation_and_causes_reverse_flow(pv_result, no_pv_result) -> None:
    pv_noon = pv_result.system.query("hour == 12").iloc[0]
    base_noon = no_pv_result.system.query("hour == 12").iloc[0]

    assert pv_noon.grid_p_mw < base_noon.grid_p_mw
    assert pv_noon.max_voltage_pu > base_noon.max_voltage_pu
    assert pv_result.summary.reverse_flow_hours
    assert pv_result.summary.reverse_flow_peak_mw > 0
    assert pv_result.summary.proxy_overload_events > 0
    assert pv_result.summary.proxy_overload_hours > 0


def test_voltage_violation_statistics_are_consistent(pv_result) -> None:
    expected_events = int(pv_result.buses.voltage_violation.sum())
    expected_hours = int(
        pv_result.buses.groupby("hour").voltage_violation.any().sum()
    )

    assert pv_result.summary.voltage_violation_events == expected_events
    assert pv_result.summary.voltage_violation_hours == expected_hours
    assert set(pv_result.branches.rating_source) == {"synthetic_baseline_1.25x"}
