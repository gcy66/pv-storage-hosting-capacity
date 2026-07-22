"""可解释的储能规则调度策略。"""

from __future__ import annotations

import pandas as pd

from src.storage.model import (
    StorageConfig,
    StorageDispatch,
    next_energy_mwh,
    validate_dispatch,
)


def build_rule_based_dispatch(
    config: StorageConfig,
    profiles: pd.DataFrame,
    *,
    pv_capacity_mw: float,
    peak_load_mw: float = 3.715,
    valley_price_threshold: float = 0.35,
    peak_price_threshold: float = 0.90,
) -> StorageDispatch:
    """生成光伏富余/峰谷电价规则调度。

    优先级为：光伏富余充电、峰价放电、无光伏日的谷价充电。每一步还会收紧
    当前能量，使剩余时段一定有能力恢复日末SOC；最后一个时间步精确回到目标。
    """

    required = {"hour", "load_factor", "pv_factor", "price_cny_per_kwh"}
    missing = required - set(profiles.columns)
    if missing:
        raise ValueError(f"规则调度曲线缺少列：{sorted(missing)}")
    if profiles.hour.tolist() != list(range(24)):
        raise ValueError("规则调度需要完整的0～23时时序。")
    if pv_capacity_mw < 0:
        raise ValueError("光伏容量不能为负数。")
    if peak_load_mw <= 0:
        raise ValueError("峰值负荷必须大于0。")

    records: list[dict[str, float | int | str]] = []
    energy = config.initial_energy_mwh
    for row in profiles.itertuples(index=False):
        hour = int(row.hour)
        load_mw = peak_load_mw * float(row.load_factor)
        pv_mw = pv_capacity_mw * float(row.pv_factor)
        surplus_mw = max(0.0, pv_mw - load_mw)
        price = float(row.price_cny_per_kwh)

        charge = 0.0
        discharge = 0.0
        reason = "idle"
        if surplus_mw > 0:
            target = config.maximum_energy_mwh
            charge = min(
                config.rated_power_mw,
                surplus_mw,
                max(0.0, (target - energy) / config.charge_efficiency / config.time_step_hours),
            )
            reason = "pv_surplus_charge"
        elif price >= peak_price_threshold:
            target = config.minimum_energy_mwh
            discharge = min(
                config.rated_power_mw,
                max(0.0, (energy - target) * config.discharge_efficiency / config.time_step_hours),
            )
            reason = "peak_price_discharge"
        elif price <= valley_price_threshold and pv_capacity_mw == 0:
            target = min(
                config.maximum_energy_mwh,
                max(config.initial_energy_mwh, 0.70 * config.rated_energy_mwh),
            )
            charge = min(
                config.rated_power_mw,
                max(0.0, (target - energy) / config.charge_efficiency / config.time_step_hours),
            )
            reason = "valley_price_charge"

        desired_end = next_energy_mwh(energy, charge, discharge, config)
        future_steps = 23 - hour
        reachable_lower = max(
            config.minimum_energy_mwh,
            config.terminal_energy_mwh
            - future_steps
            * config.rated_power_mw
            * config.charge_efficiency
            * config.time_step_hours,
        )
        reachable_upper = min(
            config.maximum_energy_mwh,
            config.terminal_energy_mwh
            + future_steps
            * config.rated_power_mw
            / config.discharge_efficiency
            * config.time_step_hours,
        )
        guarded_end = min(max(desired_end, reachable_lower), reachable_upper)
        if abs(guarded_end - desired_end) > 1e-10:
            reason = "terminal_soc_guard"
        if guarded_end >= energy:
            charge = (guarded_end - energy) / config.charge_efficiency / config.time_step_hours
            discharge = 0.0
        else:
            charge = 0.0
            discharge = (energy - guarded_end) * config.discharge_efficiency / config.time_step_hours
        if charge < 1e-12:
            charge = 0.0
        if discharge < 1e-12:
            discharge = 0.0
        if charge == 0.0 and discharge == 0.0 and reason != "idle":
            reason = "idle_at_soc_limit"
        end_energy = next_energy_mwh(energy, charge, discharge, config)
        records.append(
            {
                "hour": hour,
                "charge_mw": charge,
                "discharge_mw": discharge,
                "net_injection_mw": discharge - charge,
                "energy_start_mwh": energy,
                "energy_end_mwh": end_energy,
                "soc_start": energy / config.rated_energy_mwh,
                "soc_end": end_energy / config.rated_energy_mwh,
                "reason": reason,
            }
        )
        energy = end_energy

    dispatch = StorageDispatch(pd.DataFrame(records), "rule_based")
    validate_dispatch(dispatch, config)
    return dispatch
