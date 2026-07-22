"""24 小时连续 AC 潮流计算。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import pandapower as pp

from src.network.ieee33 import VoltageLimits, build_ieee33_network
from src.pv.model import PVInstallation, add_pv_installations
from src.storage.model import StorageConfig, StorageDispatch, validate_dispatch


@dataclass(frozen=True)
class TimeSeriesSummary:
    """24 小时系统级汇总指标，时间步长固定为 1 h。"""

    all_converged: bool
    pv_capacity_mw: float
    pv_penetration_rate: float
    peak_load_mw: float
    load_energy_mwh: float
    pv_available_energy_mwh: float
    pv_consumed_energy_mwh: float
    pv_consumption_rate: float
    active_loss_energy_mwh: float
    voltage_violation_events: int
    voltage_violation_hours: int
    reverse_flow_hours: tuple[int, ...]
    reverse_flow_peak_mw: float
    max_proxy_loading_percent: float
    proxy_overload_events: int
    proxy_overload_hours: int
    max_power_balance_residual_mw: float
    max_reactive_balance_residual_mvar: float
    storage_charge_energy_mwh: float
    storage_discharge_energy_mwh: float
    storage_equivalent_cycles: float
    storage_terminal_soc_error: float


@dataclass(frozen=True)
class TimeSeriesResult:
    """节点、支路、系统三个层次的时序结果。"""

    buses: pd.DataFrame
    branches: pd.DataFrame
    system: pd.DataFrame
    summary: TimeSeriesSummary


def derive_proxy_line_ratings(
    margin: float = 1.25,
    minimum_rating_ka: float = 0.02,
) -> pd.Series:
    """由基准工况电流生成教学用代理限值。

    对每条在运支路取基准首末端最大电流的 ``margin`` 倍，并设置最小值。
    该值只用于相对负载率比较，不代表导线真实载流量。
    """

    if margin <= 1:
        raise ValueError("代理载流量裕度必须大于1。")
    if minimum_rating_ka <= 0:
        raise ValueError("代理载流量最小值必须大于0。")
    net = build_ieee33_network()
    pp.runpp(net, algorithm="nr", numba=False, tolerance_mva=1e-8)
    currents = net.res_line[["i_from_ka", "i_to_ka"]].max(axis=1)
    ratings = (currents * margin).clip(lower=minimum_rating_ka)
    ratings.loc[~net.line.in_service.astype(bool)] = np.nan
    ratings.name = "proxy_rating_ka"
    return ratings


def run_timeseries_power_flow(
    profiles: pd.DataFrame,
    installations: Iterable[PVInstallation] = (),
    voltage_limits: VoltageLimits | None = None,
    proxy_ratings_ka: pd.Series | None = None,
    storage_config: StorageConfig | None = None,
    storage_dispatch: StorageDispatch | None = None,
    pv_curtailment_mw: Iterable[float] | None = None,
) -> TimeSeriesResult:
    """逐时更新负荷和光伏并运行 24 次 AC 潮流。

    每个时刻光伏可用功率全部注入，阶段 3 尚无主动弃光，因此可用电量等于
    消纳电量。若任一时刻不收敛会立即给出带小时编号的异常，不静默跳过。
    """

    _validate_profiles(profiles)
    limits = voltage_limits or VoltageLimits()
    pv_items = tuple(installations)
    curtailment = (
        np.zeros(24, dtype=float)
        if pv_curtailment_mw is None
        else np.asarray(tuple(pv_curtailment_mw), dtype=float)
    )
    if curtailment.shape != (24,):
        raise ValueError("弃光计划必须包含24个时段。")
    if not np.isfinite(curtailment).all() or (curtailment < 0).any():
        raise ValueError("弃光功率必须为非负有限数。")
    if (storage_config is None) != (storage_dispatch is None):
        raise ValueError("储能配置和调度必须同时提供。")
    if storage_config is not None and storage_dispatch is not None:
        validate_dispatch(storage_dispatch, storage_config)
    net = build_ieee33_network(limits)
    base_load_p = net.load.p_mw.copy()
    base_load_q = net.load.q_mvar.copy()
    sgen_indices = add_pv_installations(net, pv_items)
    storage_index: int | None = None
    if storage_config is not None:
        if storage_config.bus_id not in net.bus.index:
            raise ValueError(f"储能接入节点 {storage_config.bus_id} 不存在。")
        storage_index = int(
            pp.create_storage(
                net,
                bus=storage_config.bus_id,
                p_mw=0.0,
                q_mvar=0.0,
                max_e_mwh=storage_config.rated_energy_mwh,
                min_e_mwh=storage_config.minimum_energy_mwh,
                sn_mva=storage_config.rated_power_mw,
                soc_percent=storage_config.initial_soc * 100,
                name="BESS",
            )
        )
    ratings = proxy_ratings_ka.copy() if proxy_ratings_ka is not None else derive_proxy_line_ratings()
    if not ratings.index.equals(net.line.index):
        raise ValueError("代理载流量索引必须与网络支路索引一致。")

    bus_records: list[pd.DataFrame] = []
    branch_records: list[pd.DataFrame] = []
    system_records: list[dict[str, float | int | bool]] = []

    for row in profiles.itertuples(index=False):
        hour = int(row.hour)
        net.load.loc[:, "p_mw"] = base_load_p * float(row.load_factor)
        net.load.loc[:, "q_mvar"] = base_load_q * float(row.load_factor)

        available_by_unit = [
            item.rated_mw * float(row.pv_factor) for item in pv_items
        ]
        pv_available_mw = float(sum(available_by_unit))
        curtailed_mw = float(curtailment[hour])
        if curtailed_mw > pv_available_mw + 1e-9:
            raise ValueError(f"{hour}时弃光功率超过光伏可用功率。")
        pv_used_mw = max(0.0, pv_available_mw - curtailed_mw)
        used_ratio = pv_used_mw / pv_available_mw if pv_available_mw > 0 else 0.0
        pv_q_mvar = 0.0
        for item, sgen_index, available in zip(
            pv_items, sgen_indices, available_by_unit, strict=True
        ):
            active = available * used_ratio
            reactive = item.reactive_power_mvar(active)
            net.sgen.at[sgen_index, "p_mw"] = active
            net.sgen.at[sgen_index, "q_mvar"] = reactive
            pv_q_mvar += reactive

        storage_charge_mw = 0.0
        storage_discharge_mw = 0.0
        storage_soc_start = np.nan
        storage_soc_end = np.nan
        if storage_index is not None and storage_dispatch is not None:
            storage_row = storage_dispatch.schedule.iloc[hour]
            storage_charge_mw = float(storage_row.charge_mw)
            storage_discharge_mw = float(storage_row.discharge_mw)
            storage_soc_start = float(storage_row.soc_start)
            storage_soc_end = float(storage_row.soc_end)
            # pandapower storage采用消费者正号：正值充电、负值放电。
            net.storage.at[storage_index, "p_mw"] = (
                storage_charge_mw - storage_discharge_mw
            )
            net.storage.at[storage_index, "soc_percent"] = storage_soc_start * 100

        try:
            pp.runpp(
                net,
                algorithm="nr",
                calculate_voltage_angles=True,
                init="results" if hour > 0 else "auto",
                numba=False,
                max_iteration=30,
                tolerance_mva=1e-8,
            )
        except pp.LoadflowNotConverged as exc:
            raise RuntimeError(f"{hour}时潮流未收敛。") from exc

        bus_frame = net.res_bus[["vm_pu", "va_degree", "p_mw", "q_mvar"]].copy()
        bus_frame.insert(0, "bus_id", bus_frame.index.astype(int))
        bus_frame.insert(0, "hour", hour)
        violation_mask = (bus_frame.vm_pu < limits.minimum_pu) | (
            bus_frame.vm_pu > limits.maximum_pu
        )
        bus_frame["voltage_violation"] = violation_mask
        bus_records.append(bus_frame.reset_index(drop=True))

        branch_frame = net.res_line[
            ["p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar", "pl_mw", "i_from_ka", "i_to_ka"]
        ].copy()
        branch_frame.insert(0, "branch_id", branch_frame.index.astype(int))
        branch_frame.insert(0, "hour", hour)
        branch_frame["proxy_rating_ka"] = ratings
        branch_frame["proxy_loading_percent"] = (
            branch_frame[["i_from_ka", "i_to_ka"]].max(axis=1)
            / branch_frame.proxy_rating_ka
            * 100
        )
        branch_frame["rating_source"] = "synthetic_baseline_1.25x"
        branch_records.append(branch_frame.reset_index(drop=True))

        load_p_mw = float(net.res_load.p_mw.sum())
        load_q_mvar = float(net.res_load.q_mvar.sum())
        grid_p_mw = float(net.res_ext_grid.p_mw.sum())
        grid_q_mvar = float(net.res_ext_grid.q_mvar.sum())
        loss_mw = float(net.res_line.loc[net.line.in_service.astype(bool), "pl_mw"].sum())
        reactive_loss_mvar = float(
            net.res_line.loc[net.line.in_service.astype(bool), "ql_mvar"].sum()
        )
        power_balance_residual = (
            grid_p_mw
            + pv_used_mw
            + storage_discharge_mw
            - load_p_mw
            - storage_charge_mw
            - loss_mw
        )
        reactive_balance_residual = (
            grid_q_mvar + pv_q_mvar - load_q_mvar - reactive_loss_mvar
        )
        max_proxy_loading = float(branch_frame.proxy_loading_percent.max(skipna=True))
        system_records.append(
            {
                "hour": hour,
                "load_factor": float(row.load_factor),
                "pv_factor": float(row.pv_factor),
                "load_p_mw": load_p_mw,
                "load_q_mvar": load_q_mvar,
                "pv_available_mw": pv_available_mw,
                "pv_used_mw": pv_used_mw,
                "pv_curtailment_mw": curtailed_mw,
                "pv_q_mvar": pv_q_mvar,
                "storage_charge_mw": storage_charge_mw,
                "storage_discharge_mw": storage_discharge_mw,
                "storage_net_injection_mw": storage_discharge_mw - storage_charge_mw,
                "storage_soc_start": storage_soc_start,
                "storage_soc_end": storage_soc_end,
                "grid_p_mw": grid_p_mw,
                "grid_q_mvar": grid_q_mvar,
                "active_loss_mw": loss_mw,
                "reactive_loss_mvar": reactive_loss_mvar,
                "min_voltage_pu": float(net.res_bus.vm_pu.min()),
                "max_voltage_pu": float(net.res_bus.vm_pu.max()),
                "voltage_violation_count": int(violation_mask.sum()),
                "max_proxy_loading_percent": max_proxy_loading,
                "reverse_flow": grid_p_mw < 0,
                "power_balance_residual_mw": power_balance_residual,
                "reactive_balance_residual_mvar": reactive_balance_residual,
                "converged": bool(net.converged),
            }
        )

    buses = pd.concat(bus_records, ignore_index=True)
    branches = pd.concat(branch_records, ignore_index=True)
    system = pd.DataFrame(system_records)
    reverse = system.loc[system.reverse_flow, ["hour", "grid_p_mw"]]
    available_energy = float(system.pv_available_mw.sum())
    used_energy = float(system.pv_used_mw.sum())
    consumption_rate = used_energy / available_energy if available_energy > 0 else 1.0
    pv_capacity_mw = sum(item.rated_mw for item in pv_items)
    peak_load_mw = float(base_load_p.sum() * profiles.load_factor.max())
    summary = TimeSeriesSummary(
        all_converged=bool(system.converged.all()),
        pv_capacity_mw=pv_capacity_mw,
        pv_penetration_rate=pv_capacity_mw / peak_load_mw,
        peak_load_mw=peak_load_mw,
        load_energy_mwh=float(system.load_p_mw.sum()),
        pv_available_energy_mwh=available_energy,
        pv_consumed_energy_mwh=used_energy,
        pv_consumption_rate=consumption_rate,
        active_loss_energy_mwh=float(system.active_loss_mw.sum()),
        voltage_violation_events=int(system.voltage_violation_count.sum()),
        voltage_violation_hours=int((system.voltage_violation_count > 0).sum()),
        reverse_flow_hours=tuple(reverse.hour.astype(int).tolist()),
        reverse_flow_peak_mw=max(0.0, float((-reverse.grid_p_mw).max())) if not reverse.empty else 0.0,
        max_proxy_loading_percent=float(system.max_proxy_loading_percent.max()),
        proxy_overload_events=int((branches.proxy_loading_percent > 100).sum()),
        proxy_overload_hours=int(
            branches.assign(overload=branches.proxy_loading_percent > 100)
            .groupby("hour")
            .overload.any()
            .sum()
        ),
        max_power_balance_residual_mw=float(system.power_balance_residual_mw.abs().max()),
        max_reactive_balance_residual_mvar=float(
            system.reactive_balance_residual_mvar.abs().max()
        ),
        storage_charge_energy_mwh=float(system.storage_charge_mw.sum()),
        storage_discharge_energy_mwh=float(system.storage_discharge_mw.sum()),
        storage_equivalent_cycles=(
            float(
                (
                    system.storage_charge_mw.sum()
                    * (storage_config.charge_efficiency if storage_config else 1.0)
                    + system.storage_discharge_mw.sum()
                    / (storage_config.discharge_efficiency if storage_config else 1.0)
                )
                / (2 * storage_config.rated_energy_mwh)
            )
            if storage_config is not None
            else 0.0
        ),
        storage_terminal_soc_error=(
            abs(float(system.storage_soc_end.iloc[-1]) - storage_config.terminal_soc)
            if storage_config is not None
            else 0.0
        ),
    )
    return TimeSeriesResult(buses=buses, branches=branches, system=system, summary=summary)


def _validate_profiles(profiles: pd.DataFrame) -> None:
    required = {"hour", "load_factor", "pv_factor"}
    if not required.issubset(profiles.columns):
        raise ValueError(f"时序曲线缺少列：{sorted(required - set(profiles.columns))}")
    if profiles.hour.tolist() != list(range(24)):
        raise ValueError("阶段 3 时序必须包含按顺序排列的 0～23 时。")
    if (profiles.load_factor <= 0).any():
        raise ValueError("负荷缩放系数必须大于0。")
    if ((profiles.pv_factor < 0) | (profiles.pv_factor > 1)).any():
        raise ValueError("光伏出力系数必须位于 [0, 1]。")
