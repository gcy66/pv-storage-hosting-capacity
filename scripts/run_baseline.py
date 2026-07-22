"""运行 IEEE 33节点基准潮流并打印核心结果。"""

from __future__ import annotations

from dataclasses import asdict

from src.network.ieee33 import build_ieee33_network
from src.network.power_flow import run_base_power_flow


def main() -> None:
    """构建网络、运行潮流并输出中文指标。"""

    result = run_base_power_flow(build_ieee33_network())
    summary = asdict(result.summary)
    labels = {
        "converged": "潮流收敛",
        "total_load_p_mw": "总有功负荷 / MW",
        "total_load_q_mvar": "总无功负荷 / MVAr",
        "grid_p_mw": "主网输入有功 / MW",
        "grid_q_mvar": "主网输入无功 / MVAr",
        "active_loss_mw": "线路有功损耗 / MW",
        "min_voltage_pu": "最低电压 / p.u.",
        "min_voltage_bus": "最低电压节点（0基索引）",
        "max_voltage_pu": "最高电压 / p.u.",
        "max_voltage_bus": "最高电压节点（0基索引）",
        "voltage_violation_count": "电压越限节点数",
        "power_balance_residual_mw": "有功平衡残差 / MW",
    }
    for key, value in summary.items():
        print(f"{labels[key]}: {value}")


if __name__ == "__main__":
    main()

