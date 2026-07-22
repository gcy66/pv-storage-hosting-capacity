import pytest

from src.network.ieee33 import build_ieee33_network
from src.network.power_flow import run_base_power_flow
from src.network.validation import baseline_errors


@pytest.fixture(scope="module")
def base_result():
    return run_base_power_flow(build_ieee33_network())


def test_base_power_flow_converges(base_result) -> None:
    assert base_result.summary.converged
    assert len(base_result.buses) == 33
    assert len(base_result.branches) == 37


def test_base_result_matches_regression_reference(base_result) -> None:
    errors = baseline_errors(base_result)

    assert errors["total_load_p_mw"] < 1e-10
    assert errors["total_load_q_mvar"] < 1e-10
    assert errors["min_voltage_pu"] < 1e-6
    assert errors["active_loss_mw"] < 1e-6
    assert errors["grid_p_mw"] < 1e-6
    assert errors["min_voltage_bus"] == 0.0


def test_active_power_balance(base_result) -> None:
    # 线路损耗由逐支路浮点结果求和，允许 1 W 的绝对数值误差。
    assert abs(base_result.summary.power_balance_residual_mw) < 1e-6


def test_voltage_limits_are_applied(base_result) -> None:
    summary = base_result.summary

    assert summary.min_voltage_bus == 17
    assert summary.min_voltage_pu == pytest.approx(0.91309048, abs=1e-6)
    assert summary.max_voltage_bus == 0
    assert summary.max_voltage_pu == pytest.approx(1.0, abs=1e-9)
    assert summary.voltage_violation_count == len(base_result.voltage_violations)
    assert summary.voltage_violation_count > 0
    assert set(base_result.voltage_violations.limit_type) == {"低电压"}
