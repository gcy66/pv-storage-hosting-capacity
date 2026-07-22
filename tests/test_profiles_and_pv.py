import math

import pytest

from src.network.ieee33 import build_ieee33_network
from src.pv.model import PVInstallation, add_pv_installations, default_pv_installations
from src.pv.profiles import load_synthetic_profiles


def test_synthetic_profiles_are_complete_and_reproducible() -> None:
    first = load_synthetic_profiles()
    second = load_synthetic_profiles()

    assert first.equals(second)
    assert first.hour.tolist() == list(range(24))
    assert first.loc[first.hour == 12, "pv_factor"].item() == 1.0
    assert first.loc[first.hour == 0, "pv_factor"].item() == 0.0
    assert first.load_factor.max() == 1.0


def test_default_pv_capacity_and_nodes() -> None:
    installations = default_pv_installations()

    assert sum(item.rated_mw for item in installations) == pytest.approx(3.0)
    assert {item.bus_id for item in installations} == {17, 24, 32}


def test_constant_power_factor_reactive_power() -> None:
    pv = PVInstallation(bus_id=17, rated_mw=1.0, power_factor=0.95)
    expected = math.tan(math.acos(0.95))

    assert pv.reactive_power_mvar(1.0) == pytest.approx(expected)


def test_pv_validation_and_unknown_bus() -> None:
    with pytest.raises(ValueError):
        PVInstallation(bus_id=1, rated_mw=-1)
    with pytest.raises(ValueError):
        PVInstallation(bus_id=1, rated_mw=1, power_factor=0)
    with pytest.raises(ValueError, match="不存在"):
        add_pv_installations(build_ieee33_network(), [PVInstallation(99, 1.0)])

