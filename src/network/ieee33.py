"""IEEE 33节点辐射型配电系统建模。

数据由 pandapower ``case33bw`` 提供。pandapower 注明该数据来自 MATPOWER，
原始算例见 Baran & Wu (1989)。模型采用 12.66 kV、10 MVA 系统基准；
线路阻抗以实际欧姆值保存。

需要注意：算例中的 ``max_i_ka=99999`` 是占位值，不能用于有工程意义的
线路过载判断。阶段 2 只输出该字段，不据此作容量结论。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pandapower as pp
import pandapower.networks as pn


@dataclass(frozen=True)
class VoltageLimits:
    """节点电压合格范围，单位为 p.u.。"""

    minimum_pu: float = 0.95
    maximum_pu: float = 1.05

    def __post_init__(self) -> None:
        if self.minimum_pu <= 0:
            raise ValueError("电压下限必须大于0。")
        if self.maximum_pu <= self.minimum_pu:
            raise ValueError("电压上限必须大于电压下限。")


def build_ieee33_network(
    voltage_limits: VoltageLimits | None = None,
) -> pp.pandapowerNet:
    """创建一份相互独立的 IEEE 33节点网络实例。

    每次调用都会从 pandapower JSON 算例重新加载网络，调用者可以安全地修改
    负荷或添加元件而不污染其他实验。
    """

    limits = voltage_limits or VoltageLimits()
    net = pn.case33bw()
    net.bus.loc[:, "min_vm_pu"] = limits.minimum_pu
    net.bus.loc[:, "max_vm_pu"] = limits.maximum_pu
    _validate_case_structure(net)
    return net


def _validate_case_structure(net: pp.pandapowerNet) -> None:
    """防止上游算例变化后项目静默使用错误网络。"""

    active_lines = int(net.line.in_service.astype(bool).sum())
    if len(net.bus) != 33 or len(net.line) != 37 or active_lines != 32:
        raise ValueError(
            "IEEE 33节点算例结构异常：应包含33个节点、37条支路和32条在运支路。"
        )
    if len(net.ext_grid) != 1 or len(net.load) != 32:
        raise ValueError("IEEE 33节点算例应包含1个平衡节点和32个负荷元件。")


def bus_parameter_table(net: pp.pandapowerNet) -> pd.DataFrame:
    """返回节点参数表，不包含潮流结果。"""

    columns = ["name", "vn_kv", "min_vm_pu", "max_vm_pu", "in_service"]
    table = net.bus.loc[:, columns].copy()
    table.index.name = "bus_id"
    return table


def branch_parameter_table(net: pp.pandapowerNet) -> pd.DataFrame:
    """返回全部支路参数；断开的联络线通过 ``in_service`` 标识。"""

    columns = [
        "name",
        "from_bus",
        "to_bus",
        "length_km",
        "r_ohm_per_km",
        "x_ohm_per_km",
        "c_nf_per_km",
        "max_i_ka",
        "in_service",
    ]
    table = net.line.loc[:, columns].copy()
    table.index.name = "branch_id"
    return table


def load_parameter_table(net: pp.pandapowerNet) -> pd.DataFrame:
    """返回基准负荷参数，正值表示从网络吸收功率。"""

    columns = ["name", "bus", "p_mw", "q_mvar", "scaling", "in_service"]
    table = net.load.loc[:, columns].copy()
    table.index.name = "load_id"
    return table

