"""恒功率因数分布式光伏模型。"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, tan
from typing import Iterable

import pandapower as pp


@dataclass(frozen=True)
class PVInstallation:
    """一个光伏接入点。

    ``rated_mw`` 为额定有功容量。``power_factor`` 取正值，第一版约定光伏
    注入无功；当功率因数为 1 时无功为零。
    """

    bus_id: int
    rated_mw: float
    power_factor: float = 1.0
    name: str | None = None

    def __post_init__(self) -> None:
        if self.bus_id < 0:
            raise ValueError("光伏接入节点编号不能为负数。")
        if self.rated_mw < 0:
            raise ValueError("光伏额定容量不能为负数。")
        if not 0 < self.power_factor <= 1:
            raise ValueError("光伏功率因数必须在 (0, 1] 内。")

    def reactive_power_mvar(self, active_power_mw: float) -> float:
        """按恒功率因数计算无功注入，返回 MVAr。"""

        return active_power_mw * tan(acos(self.power_factor))


def default_pv_installations() -> tuple[PVInstallation, ...]:
    """返回阶段 3 的教学用多节点光伏方案，总容量 3 MW。"""

    return (
        PVInstallation(bus_id=17, rated_mw=1.2, name="PV-18"),
        PVInstallation(bus_id=24, rated_mw=1.0, name="PV-25"),
        PVInstallation(bus_id=32, rated_mw=0.8, name="PV-33"),
    )


def add_pv_installations(
    net: pp.pandapowerNet,
    installations: Iterable[PVInstallation],
) -> tuple[int, ...]:
    """向网络添加静态发电机并返回其 pandapower 索引。

    pandapower 的 sgen 采用发电机正号约定，因此 ``p_mw>0``、``q_mvar>0``
    分别表示向电网注入有功和无功。
    """

    indices: list[int] = []
    for position, item in enumerate(installations):
        if item.bus_id not in net.bus.index:
            raise ValueError(f"光伏接入节点 {item.bus_id} 不存在。")
        index = pp.create_sgen(
            net,
            bus=item.bus_id,
            p_mw=0.0,
            q_mvar=0.0,
            sn_mva=item.rated_mw / item.power_factor if item.rated_mw else 0.0,
            name=item.name or f"PV-{position + 1}",
            type="PV",
        )
        indices.append(int(index))
    return tuple(indices)

