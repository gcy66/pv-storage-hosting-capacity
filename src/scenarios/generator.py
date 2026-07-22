"""使用固定随机种子生成阶段 7 场景。"""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_RANDOM_SEED = 2026


def generate_scenarios(
    base_profiles: pd.DataFrame,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """返回6个可复现教学场景，不代表真实概率分布。"""

    _validate_base(base_profiles)
    rng = np.random.default_rng(seed)
    scenarios: dict[str, pd.DataFrame] = {}

    normal = base_profiles.copy(deep=True)
    scenarios["normal_sunny"] = normal

    high_pv = base_profiles.copy(deep=True)
    midday = high_pv.hour.between(10, 14)
    high_pv.loc[midday, "load_factor"] *= 0.85
    high_pv.loc[midday, "pv_factor"] = np.minimum(
        1.0, high_pv.loc[midday, "pv_factor"] * 1.10
    )
    scenarios["high_pv_low_load"] = high_pv

    evening = base_profiles.copy(deep=True)
    evening_peak = evening.hour.between(17, 21)
    evening.loc[evening_peak, "load_factor"] *= 1.15
    scenarios["evening_high_load"] = evening

    pv_drop = base_profiles.copy(deep=True)
    pv_drop.loc[pv_drop.hour.between(12, 13), "pv_factor"] *= 0.25
    scenarios["pv_sudden_drop"] = pv_drop

    pv_error = base_profiles.copy(deep=True)
    pv_noise = rng.normal(0.0, 0.10, len(pv_error))
    pv_error["pv_factor"] = np.clip(
        pv_error.pv_factor.to_numpy() * (1 + pv_noise), 0.0, 1.0
    )
    scenarios["pv_forecast_error"] = pv_error

    load_error = base_profiles.copy(deep=True)
    load_noise = rng.normal(0.0, 0.05, len(load_error))
    load_error["load_factor"] = np.clip(
        load_error.load_factor.to_numpy() * (1 + load_noise), 0.05, None
    )
    scenarios["load_forecast_error"] = load_error
    return scenarios


def _validate_base(profiles: pd.DataFrame) -> None:
    required = {"hour", "load_factor", "pv_factor", "price_cny_per_kwh"}
    missing = required - set(profiles.columns)
    if missing:
        raise ValueError(f"场景基础曲线缺少列：{sorted(missing)}")
    if profiles.hour.tolist() != list(range(24)):
        raise ValueError("场景基础曲线必须包含0～23时。")

