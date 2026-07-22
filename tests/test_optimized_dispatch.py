import numpy as np
import pytest

from src.network.timeseries import run_timeseries_power_flow
from src.optimization.storage_dispatch import (
    OptimizationWeights,
    optimize_storage_dispatch,
)
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.storage.model import StorageConfig, validate_dispatch


@pytest.fixture(scope="module")
def profiles():
    return load_synthetic_profiles()


@pytest.fixture(scope="module")
def config():
    return StorageConfig()


@pytest.fixture(scope="module")
def optimized(config, profiles):
    return optimize_storage_dispatch(
        config, profiles, default_pv_installations()
    )


def test_milp_returns_physical_dispatch(config, optimized) -> None:
    validate_dispatch(optimized.dispatch, config, tolerance=1e-6)
    schedule = optimized.dispatch.schedule

    assert optimized.mip_gap <= 1e-6
    assert not ((schedule.charge_mw > 1e-8) & (schedule.discharge_mw > 1e-8)).any()
    assert schedule.soc_end.iloc[-1] == pytest.approx(config.terminal_soc, abs=1e-6)
    assert optimized.objective.total_objective_cny > 0


def test_curtailment_is_bounded_by_available_pv(profiles, optimized) -> None:
    available = 3.0 * profiles.pv_factor.to_numpy()

    assert (optimized.pv_curtailment_mw >= 0).all()
    assert (optimized.pv_curtailment_mw <= available + 1e-8).all()


def test_optimized_dispatch_passes_ac_power_flow(config, profiles, optimized) -> None:
    baseline = run_timeseries_power_flow(profiles, default_pv_installations())
    ac_result = run_timeseries_power_flow(
        profiles,
        default_pv_installations(),
        storage_config=config,
        storage_dispatch=optimized.dispatch,
        pv_curtailment_mw=optimized.pv_curtailment_mw,
    )

    assert ac_result.summary.all_converged
    assert ac_result.summary.max_power_balance_residual_mw < 1e-6
    assert ac_result.summary.storage_terminal_soc_error < 1e-6
    assert ac_result.summary.pv_consumed_energy_mwh == pytest.approx(
        ac_result.summary.pv_available_energy_mwh
        - optimized.pv_curtailment_mw.sum()
    )
    baseline_voltage = baseline.buses.vm_pu.to_numpy()
    optimized_voltage = ac_result.buses.vm_pu.to_numpy()
    relative_lower = np.minimum(baseline_voltage, 0.95) - 1e-5
    relative_upper = np.maximum(baseline_voltage, 1.05) + 1e-5
    assert not (
        (optimized_voltage < relative_lower) | (optimized_voltage > relative_upper)
    ).any()
    assert not (-ac_result.system.grid_p_mw > 0.5 + 1e-8).any()


def test_invalid_curtailment_plan_is_rejected(profiles) -> None:
    invalid = np.zeros(24)
    invalid[0] = 0.1

    with pytest.raises(ValueError, match="超过"):
        run_timeseries_power_flow(
            profiles,
            default_pv_installations(),
            pv_curtailment_mw=invalid,
        )


def test_negative_optimization_weight_is_rejected() -> None:
    with pytest.raises(ValueError):
        OptimizationWeights(storage_throughput_cny_per_mwh=-1)
