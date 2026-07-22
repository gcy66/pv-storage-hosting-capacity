import pandas as pd
import pytest

from src.optimization.siting_sizing import (
    InvestmentAssumptions,
    grid_search_siting_sizing,
    recommended_configuration,
)
from src.optimization.storage_dispatch import optimize_storage_dispatch
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.scenarios.evaluation import evaluate_dispatch_scenarios
from src.scenarios.generator import generate_scenarios
from src.storage.model import StorageConfig


@pytest.fixture(scope="module")
def profiles():
    return load_synthetic_profiles()


def test_scenarios_are_reproducible_and_distinct(profiles) -> None:
    first = generate_scenarios(profiles, seed=2026)
    second = generate_scenarios(profiles, seed=2026)

    assert set(first) == {
        "normal_sunny",
        "high_pv_low_load",
        "evening_high_load",
        "pv_sudden_drop",
        "pv_forecast_error",
        "load_forecast_error",
    }
    assert all(first[name].equals(second[name]) for name in first)
    assert (
        first["pv_sudden_drop"].query("hour == 12").pv_factor.item()
        < profiles.query("hour == 12").pv_factor.item()
    )


def test_scenario_evaluation_uses_fixed_dispatch(profiles) -> None:
    config = StorageConfig()
    pv = default_pv_installations()
    optimized = optimize_storage_dispatch(config, profiles, pv)
    table = evaluate_dispatch_scenarios(
        generate_scenarios(profiles),
        config,
        optimized.dispatch,
        pv,
        optimized.pv_curtailment_mw,
    )

    assert len(table) == 6
    assert table.voltage_qualification_rate.between(0, 1).all()
    assert (table.purchase_cost_cny > 0).all()
    assert (table.constraint_violation_count >= 0).all()


def test_small_siting_sizing_grid_returns_recommendation(profiles) -> None:
    results = grid_search_siting_sizing(
        profiles,
        default_pv_installations(),
        candidate_buses=[17, 24],
        power_options_mw=[0.25],
        energy_options_mwh=[0.5],
    )
    recommendation = recommended_configuration(results)

    assert len(results) == 2
    assert set(results.bus_id) == {17, 24}
    assert results.ac_feasible.any()
    assert recommendation.bus_id in {17, 24}


def test_invalid_investment_and_grid_inputs(profiles) -> None:
    with pytest.raises(ValueError):
        InvestmentAssumptions(lifetime_years=0)
    with pytest.raises(ValueError):
        grid_search_siting_sizing(
            profiles,
            default_pv_installations(),
            candidate_buses=[],
            power_options_mw=[0.5],
            energy_options_mwh=[1.0],
        )

