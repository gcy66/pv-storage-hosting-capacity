"""阶段 3 使用的可复现教学曲线。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "raw" / "synthetic_24h_profiles.csv"
)


def load_synthetic_profiles(path: str | Path | None = None) -> pd.DataFrame:
    """读取并校验 24 小时负荷/PV标幺曲线。

    数据是确定性教学合成数据，不代表真实电网或气象观测。由于生成规则不含
    随机抽样，重复读取会得到完全一致的结果；后续随机场景统一使用种子 2026。
    """

    profile_path = Path(path) if path is not None else DEFAULT_PROFILE_PATH
    if not profile_path.is_file():
        raise FileNotFoundError(f"时序曲线文件不存在：{profile_path}")
    profiles = pd.read_csv(profile_path)
    required = ["hour", "load_factor", "pv_factor", "price_cny_per_kwh"]
    if list(profiles.columns) != required:
        raise ValueError(f"曲线列必须严格为 {required}。")
    if profiles.hour.tolist() != list(range(24)):
        raise ValueError("曲线必须包含按顺序排列的 0～23 时。")
    if profiles[["load_factor", "pv_factor"]].isna().any().any():
        raise ValueError("负荷和光伏曲线不得包含空值。")
    if (profiles.load_factor <= 0).any():
        raise ValueError("负荷缩放系数必须大于0。")
    if ((profiles.pv_factor < 0) | (profiles.pv_factor > 1)).any():
        raise ValueError("光伏出力系数必须位于 [0, 1]。")
    if (profiles.price_cny_per_kwh < 0).any():
        raise ValueError("分时电价不能为负数。")
    return profiles.astype(
        {
            "hour": int,
            "load_factor": float,
            "pv_factor": float,
            "price_cny_per_kwh": float,
        }
    )
