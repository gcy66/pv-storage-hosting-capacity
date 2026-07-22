import networkx as nx
import pytest

from src.network.ieee33 import (
    VoltageLimits,
    branch_parameter_table,
    build_ieee33_network,
    load_parameter_table,
)


def test_case_structure_and_base_load() -> None:
    net = build_ieee33_network()

    assert len(net.bus) == 33
    assert len(net.line) == 37
    assert int(net.line.in_service.sum()) == 32
    assert int((~net.line.in_service).sum()) == 5
    assert len(net.load) == 32
    assert net.load.p_mw.sum() == pytest.approx(3.715, abs=1e-12)
    assert net.load.q_mvar.sum() == pytest.approx(2.300, abs=1e-12)


def test_active_network_is_radial_and_connected() -> None:
    net = build_ieee33_network()
    active = branch_parameter_table(net).query("in_service")
    graph = nx.Graph()
    graph.add_nodes_from(net.bus.index)
    graph.add_edges_from(active[["from_bus", "to_bus"]].itertuples(index=False, name=None))

    assert nx.is_tree(graph)


def test_parameter_tables_preserve_sign_and_switch_state() -> None:
    net = build_ieee33_network()
    loads = load_parameter_table(net)
    branches = branch_parameter_table(net)

    assert (loads.p_mw >= 0).all()
    assert (loads.q_mvar >= 0).all()
    assert len(branches.query("not in_service")) == 5
    assert (branches.max_i_ka == 99999.0).all()


def test_network_instances_are_independent() -> None:
    first = build_ieee33_network()
    second = build_ieee33_network()
    first.load.loc[0, "p_mw"] = 999.0

    assert second.load.loc[0, "p_mw"] != 999.0


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [(0.0, 1.05), (1.05, 1.05), (1.06, 1.05)],
)
def test_invalid_voltage_limits_are_rejected(minimum: float, maximum: float) -> None:
    with pytest.raises(ValueError):
        VoltageLimits(minimum, maximum)

