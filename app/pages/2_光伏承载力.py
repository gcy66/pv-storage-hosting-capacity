"""光伏承载力交互评估。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import configure_page, profiles
from src.optimization.hosting_capacity import (
    HostingCapacityConstraints,
    compare_candidate_buses,
    search_hosting_capacity,
)


configure_page("光伏承载力评估")
with st.form("hosting_capacity_form"):
    buses = st.multiselect("光伏接入节点（0基索引）", list(range(1, 33)), default=[17, 24, 32])
    voltage_mode_label = st.selectbox("电压约束口径", ["相对基准不恶化", "绝对0.95～1.05 p.u."])
    use_proxy = st.checkbox("启用代理线路热约束", value=True)
    reverse_limit = st.number_input("允许反向潮流/MW", min_value=0.0, value=0.5, step=0.1)
    max_capacity = st.number_input("最大搜索容量/MW", min_value=0.5, value=5.0, step=0.5)
    submitted = st.form_submit_button("开始承载力计算", type="primary")

if submitted:
    if not buses:
        st.error("至少选择一个接入节点。")
    else:
        constraints = HostingCapacityConstraints(
            voltage_mode="baseline_relative" if voltage_mode_label.startswith("相对") else "absolute",
            proxy_loading_limit_percent=100.0 if use_proxy else None,
            reverse_flow_limit_mw=reverse_limit,
        )
        try:
            with st.spinner("正在执行容量括界和二分搜索…"):
                result = search_hosting_capacity(
                    buses,
                    profiles(),
                    constraints,
                    initial_step_mw=0.5,
                    capacity_tolerance_mw=0.01,
                    maximum_capacity_mw=max_capacity,
                )
                comparison = compare_candidate_buses(
                    buses,
                    profiles(),
                    constraints,
                    initial_step_mw=0.5,
                    capacity_tolerance_mw=0.02,
                    maximum_capacity_mw=max_capacity,
                )
            columns = st.columns(4)
            columns[0].metric("可行容量下界", f"{result.maximum_feasible_capacity_mw:.3f} MW")
            columns[1].metric(
                "不可行上界",
                "未找到" if result.infeasible_upper_bound_mw is None else f"{result.infeasible_upper_bound_mw:.3f} MW",
            )
            columns[2].metric("光伏渗透率", f"{result.penetration_rate:.1%}")
            columns[3].metric("迭代次数", result.iterations)
            if result.limiting_violations:
                first = result.limiting_violations[0]
                st.warning(
                    f"首个限制：{first.constraint}；{first.hour}时；"
                    f"{first.element_type} {first.element_id}；实际{first.actual:.4f}{first.unit}。"
                )
            if not result.base_case_feasible:
                st.error("当前约束下无光伏基准工况已不可行，0 MW不是物理承载力结论。")
            st.subheader("单节点承载力比较")
            st.bar_chart(comparison.set_index("bus_id").hosting_capacity_mw)
            st.dataframe(comparison, width="stretch", hide_index=True)
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
else:
    st.info("绝对电压口径下，原始IEEE 33节点基准已经低压；建议优先查看相对基准口径。")
