"""根据真实实验CSV生成作品集图表，不手工填写结果。"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MPL_CONFIG_DIR = ROOT / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd


FIGURE_DIR = ROOT / "outputs" / "figures"


def _configure_font() -> None:
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font_path)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def architecture_figure() -> None:
    figure, axis = plt.subplots(figsize=(16, 9))
    axis.set_xlim(0, 16)
    axis.set_ylim(0, 9)
    axis.axis("off")
    layers = [
        (0.7, 6.4, 3.0, 1.5, "数据层", "IEEE 33节点\n24h负荷/PV/电价\n固定种子场景"),
        (4.3, 6.4, 3.0, 1.5, "模型层", "AC潮流 · 光伏\n储能SOC · 指标"),
        (7.9, 6.4, 3.0, 1.5, "算法层", "承载力二分搜索\n规则调度 · MILP\n选址定容网格搜索"),
        (11.5, 6.4, 3.0, 1.5, "校验层", "pandapower AC复核\n功率/SOC/约束检查\npytest回归测试"),
        (2.5, 3.3, 4.5, 1.6, "应用层", "Streamlit 6页中文平台\n参数调整 · Plotly图表 · 异常提示"),
        (9.0, 3.3, 4.5, 1.6, "交付层", "CSV实验结果 · 关键图表\n数学模型 · 实验报告\n简历与面试材料"),
    ]
    colors = ["#dbeafe", "#dcfce7", "#fef3c7", "#fee2e2", "#ede9fe", "#cffafe"]
    for (x, y, width, height, title, text), color in zip(layers, colors, strict=True):
        patch = FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.12,rounding_size=0.12",
            facecolor=color, edgecolor="#334155", linewidth=1.4
        )
        axis.add_patch(patch)
        axis.text(x + width / 2, y + height * 0.70, title, ha="center", va="center", fontsize=16, weight="bold")
        axis.text(x + width / 2, y + height * 0.35, text, ha="center", va="center", fontsize=11)
    for start, end in [
        ((3.7, 7.15), (4.3, 7.15)),
        ((7.3, 7.15), (7.9, 7.15)),
        ((10.9, 7.15), (11.5, 7.15)),
        ((9.4, 6.4), (6.0, 4.9)),
        ((12.9, 6.4), (11.3, 4.9)),
        ((7.0, 4.1), (9.0, 4.1)),
    ]:
        axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, linewidth=1.5, color="#475569"))
    axis.text(8, 8.5, "配电网光伏承载力与储能优化平台——系统架构", ha="center", fontsize=24, weight="bold")
    axis.text(8, 1.1, "闭环：建模 → 时序潮流 → 承载力 → 储能优化 → AC复核 → 场景评估 → 报告", ha="center", fontsize=15)
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "system_architecture.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def scheme_comparison_figure() -> None:
    data = pd.read_csv(ROOT / "outputs" / "stage6" / "three_scheme_comparison.csv")
    labels = {"A_no_storage": "无储能", "B_rule": "规则储能", "C_optimized": "优化储能"}
    data["方案"] = data.case.map(labels)
    metrics = [
        ("comparison_operating_cost_cny", "对比运行成本", "元"),
        ("active_loss_energy_mwh", "有功网损电量", "MWh"),
        ("reverse_flow_peak_mw", "反向潮流峰值", "MW"),
        ("equivalent_cycles", "等效循环次数", "次"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    colors = ["#94a3b8", "#60a5fa", "#22c55e"]
    for axis, (column, title, unit) in zip(axes.flat, metrics, strict=True):
        bars = axis.bar(data["方案"], data[column], color=colors)
        axis.set_title(title, fontsize=14, weight="bold")
        axis.set_ylabel(unit)
        axis.grid(axis="y", alpha=0.25)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    figure.suptitle("无储能、规则储能与优化储能——AC潮流复核", fontsize=20, weight="bold")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "three_scheme_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def scenario_figure() -> None:
    data = pd.read_csv(ROOT / "outputs" / "stage7" / "scenario_robustness.csv")
    names = {
        "normal_sunny": "正常晴天", "high_pv_low_load": "高光伏低负荷",
        "evening_high_load": "晚高峰", "pv_sudden_drop": "光伏骤降",
        "pv_forecast_error": "光伏误差", "load_forecast_error": "负荷误差",
    }
    data["场景"] = data.scenario.map(names)
    figure, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    axes[0].bar(data["场景"], data.purchase_cost_cny, color="#60a5fa")
    axes[0].set_ylabel("购电成本/元")
    axes[0].set_title("多场景运行成本", fontsize=14, weight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    colors = ["#ef4444" if value > 0 else "#22c55e" for value in data.constraint_violation_count]
    axes[1].bar(data["场景"], data.constraint_violation_count, color=colors)
    axes[1].set_ylabel("约束违背次数")
    axes[1].set_title("相对电压与反送约束违背", fontsize=14, weight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    figure.suptitle("推荐储能配置的场景鲁棒性", fontsize=20, weight="bold")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "scenario_robustness.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _configure_font()
    architecture_figure()
    scheme_comparison_figure()
    scenario_figure()
    print(f"图表已生成到 {FIGURE_DIR}")


if __name__ == "__main__":
    main()
