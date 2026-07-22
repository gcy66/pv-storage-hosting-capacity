from dataclasses import replace

import pandas as pd
import pytest

from src.network.timeseries import run_timeseries_power_flow
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.storage.model import StorageConfig, StorageDispatch, validate_dispatch
from src.storage.rule_dispatch import build_rule_based_dispatch


@pytest.fixture(scope="module")
def profiles():
    return load_synthetic_profiles()


@pytest.fixture(scope="module")
def config():
    return StorageConfig()


@pytest.fixture(scope="module")
def dispatch(config, profiles):
    return build_rule_based_dispatch(config, profiles, pv_capacity_mw=3.0)


def test_storage_config_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        StorageConfig(rated_power_mw=0)
    with pytest.raises(ValueError):
        StorageConfig(minimum_soc=0.9, maximum_soc=0.1)
    with pytest.raises(ValueError):
        StorageConfig(charge_efficiency=1.1)


def test_rule_dispatch_satisfies_all_physical_constraints(config, dispatch) -> None:
    validate_dispatch(dispatch, config)
    schedule = dispatch.schedule

    assert len(schedule) == 24
    assert not ((schedule.charge_mw > 0) & (schedule.discharge_mw > 0)).any()
    assert (schedule.soc_end >= config.minimum_soc - 1e-8).all()
    assert (schedule.soc_end <= config.maximum_soc + 1e-8).all()
    assert schedule.soc_end.iloc[-1] == pytest.approx(config.terminal_soc, abs=1e-10)
    assert (schedule.charge_mw > 0).any()
    assert (schedule.discharge_mw > 0).any()


def test_efficiency_and_time_step_are_applied(config, dispatch) -> None:
    row = dispatch.schedule.query("charge_mw > 0").iloc[0]
    expected = (
        row.energy_start_mwh
        + config.charge_efficiency * row.charge_mw * config.time_step_hours
    )
    assert row.energy_end_mwh == pytest.approx(expected)


def test_dispatch_validation_detects_simultaneous_charge_discharge(config, dispatch) -> None:
    broken = dispatch.schedule.copy()
    broken.loc[0, ["charge_mw", "discharge_mw"]] = [0.1, 0.1]
    broken.loc[0, "net_injection_mw"] = 0.0

    with pytest.raises(ValueError, match="同时"):
        validate_dispatch(StorageDispatch(broken, "broken"), config)


def test_storage_timeseries_power_balance_and_terminal_soc(config, dispatch, profiles) -> None:
    result = run_timeseries_power_flow(
        profiles,
        default_pv_installations(),
        storage_config=config,
        storage_dispatch=dispatch,
    )

    assert result.summary.all_converged
    assert result.summary.max_power_balance_residual_mw < 1e-6
    assert result.summary.storage_terminal_soc_error < 1e-10
    assert result.summary.storage_charge_energy_mwh > 0
    assert result.summary.storage_discharge_energy_mwh > 0
    assert result.summary.storage_equivalent_cycles > 0


def test_rule_storage_reduces_reverse_peak_and_evening_grid_import(config, dispatch, profiles) -> None:
    without = run_timeseries_power_flow(profiles, default_pv_installations())
    with_storage = run_timeseries_power_flow(
        profiles,
        default_pv_installations(),
        storage_config=config,
        storage_dispatch=dispatch,
    )

    assert with_storage.summary.reverse_flow_peak_mw < without.summary.reverse_flow_peak_mw
    base_peak = without.system.query("17 <= hour <= 21").grid_p_mw.max()
    storage_peak = with_storage.system.query("17 <= hour <= 21").grid_p_mw.max()
    assert storage_peak < base_peak


def test_storage_requires_config_and_dispatch_together(profiles, config, dispatch) -> None:
    with pytest.raises(ValueError, match="同时"):
        run_timeseries_power_flow(profiles, storage_config=config)
    with pytest.raises(ValueError, match="同时"):
        run_timeseries_power_flow(profiles, storage_dispatch=dispatch)
