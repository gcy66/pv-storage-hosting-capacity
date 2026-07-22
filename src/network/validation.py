"""IEEE 33节点基准结果校验。"""

from __future__ import annotations

from dataclasses import dataclass

from src.network.power_flow import PowerFlowResult


@dataclass(frozen=True)
class BaselineReference:
    """pandapower 3.5.4 case33bw 牛顿法基准值。

    这些值是项目在固定输入下复现得到的回归基线，不冒充现场数据。
    """

    total_load_p_mw: float = 3.715
    total_load_q_mvar: float = 2.300
    min_voltage_pu: float = 0.91309048
    min_voltage_bus: int = 17
    active_loss_mw: float = 0.20267711
    grid_p_mw: float = 3.91767704


def baseline_errors(
    result: PowerFlowResult,
    reference: BaselineReference | None = None,
) -> dict[str, float]:
    """返回计算结果相对回归基线的绝对误差。"""

    ref = reference or BaselineReference()
    summary = result.summary
    return {
        "total_load_p_mw": abs(summary.total_load_p_mw - ref.total_load_p_mw),
        "total_load_q_mvar": abs(summary.total_load_q_mvar - ref.total_load_q_mvar),
        "min_voltage_pu": abs(summary.min_voltage_pu - ref.min_voltage_pu),
        "active_loss_mw": abs(summary.active_loss_mw - ref.active_loss_mw),
        "grid_p_mw": abs(summary.grid_p_mw - ref.grid_p_mw),
        "min_voltage_bus": float(summary.min_voltage_bus != ref.min_voltage_bus),
    }

