"""单时刻 AC 潮流计算及统一结果整理。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pandapower as pp

from src.network.ieee33 import VoltageLimits


@dataclass(frozen=True)
class PowerFlowSummary:
    """单时刻潮流的系统级指标。"""

    converged: bool
    total_load_p_mw: float
    total_load_q_mvar: float
    grid_p_mw: float
    grid_q_mvar: float
    active_loss_mw: float
    min_voltage_pu: float
    min_voltage_bus: int
    max_voltage_pu: float
    max_voltage_bus: int
    voltage_violation_count: int
    power_balance_residual_mw: float


@dataclass(frozen=True)
class PowerFlowResult:
    """单时刻潮流结果。表中功率单位为 MW/MVAr。"""

    buses: pd.DataFrame
    branches: pd.DataFrame
    voltage_violations: pd.DataFrame
    summary: PowerFlowSummary


def run_base_power_flow(
    net: pp.pandapowerNet,
    voltage_limits: VoltageLimits | None = None,
) -> PowerFlowResult:
    """运行牛顿—拉夫逊 AC 潮流并返回独立结果副本。

    主网功率 ``grid_p_mw > 0`` 表示从上级电网购电。阶段 2 网络无发电和
    储能，因此有功平衡残差定义为 ``主网输入-负荷-线路损耗``。
    """

    limits = voltage_limits or VoltageLimits()
    try:
        pp.runpp(
            net,
            algorithm="nr",
            calculate_voltage_angles=True,
            init="auto",
            numba=False,
            max_iteration=30,
            tolerance_mva=1e-8,
        )
    except pp.LoadflowNotConverged as exc:
        raise RuntimeError("IEEE 33节点潮流未收敛，请检查网络参数和负荷。") from exc

    buses = net.res_bus.loc[:, ["vm_pu", "va_degree", "p_mw", "q_mvar"]].copy()
    buses.index.name = "bus_id"

    branch_columns = [
        "p_from_mw",
        "q_from_mvar",
        "p_to_mw",
        "q_to_mvar",
        "pl_mw",
        "ql_mvar",
        "i_from_ka",
        "i_to_ka",
        "loading_percent",
    ]
    branches = net.res_line.loc[:, branch_columns].copy()
    branches.insert(0, "in_service", net.line.in_service.astype(bool))
    branches.index.name = "branch_id"

    violation_mask = (buses.vm_pu < limits.minimum_pu) | (
        buses.vm_pu > limits.maximum_pu
    )
    violations = buses.loc[violation_mask].copy()
    violations["limit_type"] = ""
    violations.loc[violations.vm_pu < limits.minimum_pu, "limit_type"] = "低电压"
    violations.loc[violations.vm_pu > limits.maximum_pu, "limit_type"] = "高电压"

    active_line_mask = net.line.in_service.astype(bool)
    active_loss_mw = float(net.res_line.loc[active_line_mask, "pl_mw"].sum())
    total_load_p_mw = float(net.res_load.p_mw.sum())
    total_load_q_mvar = float(net.res_load.q_mvar.sum())
    grid_p_mw = float(net.res_ext_grid.p_mw.sum())
    grid_q_mvar = float(net.res_ext_grid.q_mvar.sum())

    min_bus = int(buses.vm_pu.idxmin())
    max_bus = int(buses.vm_pu.idxmax())
    summary = PowerFlowSummary(
        converged=bool(net.converged),
        total_load_p_mw=total_load_p_mw,
        total_load_q_mvar=total_load_q_mvar,
        grid_p_mw=grid_p_mw,
        grid_q_mvar=grid_q_mvar,
        active_loss_mw=active_loss_mw,
        min_voltage_pu=float(buses.at[min_bus, "vm_pu"]),
        min_voltage_bus=min_bus,
        max_voltage_pu=float(buses.at[max_bus, "vm_pu"]),
        max_voltage_bus=max_bus,
        voltage_violation_count=int(violation_mask.sum()),
        power_balance_residual_mw=grid_p_mw - total_load_p_mw - active_loss_mw,
    )
    return PowerFlowResult(
        buses=buses,
        branches=branches,
        voltage_violations=violations,
        summary=summary,
    )

