"""运行阶段 3 默认 24 小时时序潮流。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from src.network.timeseries import run_timeseries_power_flow
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 IEEE 33节点阶段3时序潮流")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="可选：将节点、支路和系统时序结果导出到指定目录",
    )
    args = parser.parse_args()
    result = run_timeseries_power_flow(
        load_synthetic_profiles(),
        default_pv_installations(),
    )
    for key, value in asdict(result.summary).items():
        print(f"{key}: {value}")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result.buses.to_csv(args.output_dir / "bus_timeseries.csv", index=False)
        result.branches.to_csv(args.output_dir / "branch_timeseries.csv", index=False)
        result.system.to_csv(args.output_dir / "system_timeseries.csv", index=False)
        print(f"CSV 已导出到: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
