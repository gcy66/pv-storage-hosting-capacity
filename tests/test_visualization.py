import plotly.graph_objects as go

from src.network.ieee33 import build_ieee33_network
from src.network.timeseries import run_timeseries_power_flow
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.storage.model import StorageConfig
from src.storage.rule_dispatch import build_rule_based_dispatch
from src.visualization.charts import (
    branch_loading_figure,
    storage_dispatch_figure,
    topology_figure,
    voltage_envelope_figure,
    voltage_profile_figure,
)


def test_visualization_functions_return_plotly_figures() -> None:
    profiles = load_synthetic_profiles()
    result = run_timeseries_power_flow(profiles, default_pv_installations())
    config = StorageConfig()
    dispatch = build_rule_based_dispatch(config, profiles, pv_capacity_mw=3.0)

    figures = [
        topology_figure(build_ieee33_network()),
        voltage_profile_figure(result.buses, 12),
        voltage_envelope_figure(result.system),
        branch_loading_figure(result.branches, 12),
        storage_dispatch_figure(dispatch.schedule),
    ]
    assert all(isinstance(figure, go.Figure) for figure in figures)
    assert all(figure.data for figure in figures)

