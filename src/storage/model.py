"""储能参数、SOC递推和调度校验。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StorageConfig:
    """单台储能配置，功率单位 MW、能量单位 MWh。"""

    bus_id: int = 24
    rated_power_mw: float = 0.5
    rated_energy_mwh: float = 1.0
    minimum_soc: float = 0.10
    maximum_soc: float = 0.90
    initial_soc: float = 0.50
    terminal_soc: float = 0.50
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    time_step_hours: float = 1.0

    def __post_init__(self) -> None:
        if self.bus_id < 0:
            raise ValueError("储能接入节点不能为负数。")
        if self.rated_power_mw <= 0 or self.rated_energy_mwh <= 0:
            raise ValueError("储能额定功率和容量必须大于0。")
        if not 0 <= self.minimum_soc < self.maximum_soc <= 1:
            raise ValueError("SOC上下限必须满足 0<=下限<上限<=1。")
        if not self.minimum_soc <= self.initial_soc <= self.maximum_soc:
            raise ValueError("初始SOC必须位于上下限内。")
        if not self.minimum_soc <= self.terminal_soc <= self.maximum_soc:
            raise ValueError("日末SOC必须位于上下限内。")
        if not 0 < self.charge_efficiency <= 1:
            raise ValueError("充电效率必须位于 (0, 1]。")
        if not 0 < self.discharge_efficiency <= 1:
            raise ValueError("放电效率必须位于 (0, 1]。")
        if self.time_step_hours <= 0:
            raise ValueError("时间步长必须大于0。")

    @property
    def minimum_energy_mwh(self) -> float:
        return self.minimum_soc * self.rated_energy_mwh

    @property
    def maximum_energy_mwh(self) -> float:
        return self.maximum_soc * self.rated_energy_mwh

    @property
    def initial_energy_mwh(self) -> float:
        return self.initial_soc * self.rated_energy_mwh

    @property
    def terminal_energy_mwh(self) -> float:
        return self.terminal_soc * self.rated_energy_mwh


@dataclass(frozen=True)
class StorageDispatch:
    """24 小时调度表。

    ``charge_mw`` 与 ``discharge_mw`` 均为非负量；``net_injection_mw`` 为
    放电减充电，正值表示储能向交流网络注入有功。
    """

    schedule: pd.DataFrame
    strategy_name: str


def next_energy_mwh(
    energy_mwh: float,
    charge_mw: float,
    discharge_mw: float,
    config: StorageConfig,
) -> float:
    """按充放电效率推进一个时间步。"""

    return (
        energy_mwh
        + config.charge_efficiency * charge_mw * config.time_step_hours
        - discharge_mw / config.discharge_efficiency * config.time_step_hours
    )


def validate_dispatch(
    dispatch: StorageDispatch,
    config: StorageConfig,
    tolerance: float = 1e-8,
) -> None:
    """校验功率、SOC、效率递推、互斥和日末约束。"""

    frame = dispatch.schedule
    required = {
        "hour",
        "charge_mw",
        "discharge_mw",
        "net_injection_mw",
        "energy_start_mwh",
        "energy_end_mwh",
        "soc_start",
        "soc_end",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"储能调度缺少列：{sorted(missing)}")
    if frame.hour.tolist() != list(range(24)):
        raise ValueError("储能调度必须包含按顺序排列的 0～23 时。")
    if frame[list(required - {"hour"})].isna().any().any():
        raise ValueError("储能调度不能包含空值。")
    if (frame[["charge_mw", "discharge_mw"]] < -tolerance).any().any():
        raise ValueError("充放电功率不能为负数。")
    if (frame.charge_mw > config.rated_power_mw + tolerance).any() or (
        frame.discharge_mw > config.rated_power_mw + tolerance
    ).any():
        raise ValueError("充放电功率超过额定功率。")
    if ((frame.charge_mw > tolerance) & (frame.discharge_mw > tolerance)).any():
        raise ValueError("同一时刻不允许同时充电和放电。")
    if not np.allclose(
        frame.net_injection_mw,
        frame.discharge_mw - frame.charge_mw,
        atol=tolerance,
        rtol=0,
    ):
        raise ValueError("储能净注入功率符号不一致。")

    expected_start = config.initial_energy_mwh
    for row in frame.itertuples(index=False):
        if abs(row.energy_start_mwh - expected_start) > tolerance:
            raise ValueError(f"{row.hour}时储能起始能量不连续。")
        expected_end = next_energy_mwh(
            row.energy_start_mwh,
            row.charge_mw,
            row.discharge_mw,
            config,
        )
        if abs(row.energy_end_mwh - expected_end) > tolerance:
            raise ValueError(f"{row.hour}时SOC递推不满足效率公式。")
        if not (
            config.minimum_energy_mwh - tolerance
            <= row.energy_end_mwh
            <= config.maximum_energy_mwh + tolerance
        ):
            raise ValueError(f"{row.hour}时SOC越界。")
        if abs(row.soc_start - row.energy_start_mwh / config.rated_energy_mwh) > tolerance:
            raise ValueError(f"{row.hour}时起始SOC与能量不一致。")
        if abs(row.soc_end - row.energy_end_mwh / config.rated_energy_mwh) > tolerance:
            raise ValueError(f"{row.hour}时结束SOC与能量不一致。")
        expected_start = row.energy_end_mwh
    if abs(expected_start - config.terminal_energy_mwh) > tolerance:
        raise ValueError("日末SOC不满足约束。")

