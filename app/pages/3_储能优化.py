"""储能规则与优化调度对比。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.common import configure_page, default_storage_analysis, profiles
from src.network.timeseries import run_timeseries_power_flow
from src.optimization.storage_dispatch import optimize_storage_dispatch
from src.pv.model import default_pv_installations
from src.storage.model import StorageConfig
from src.storage.rule_dispatch import build_rule_based_dispatch
from src.visualization.charts import storage_dispatch_figure


configure_page("储能优化")
with st.form("storage_form"):
    bus = st.selectbox("储能候选节点", [17, 24, 32], index=1)
    power = st.number_input("额定功率/MW", min_value=0.1, max_value=1.0, value=0.5, step=0.05)
    energy = st.number_input("额定容量/MWh", min_value=0.2, max_value=3.0, value=1.0, step=0.1)
    initial_soc = st.slider("初始及日末SOC", 0.1, 0.9, 0.5, 0.05)
    submitted = st.form_submit_button("计算三方案", type="primary")

if submitted:
    config = StorageConfig(
        bus_id=bus,
        rated_power_mw=power,
        rated_energy_mwh=energy,
        initial_soc=initial_soc,
        terminal_soc=initial_soc,
    )
    pv = default_pv_installations()
    with st.spinner("正在求解MILP并执行AC潮流复核…"):
        no_storage = run_timeseries_power_flow(profiles(), pv)
        rule_dispatch = build_rule_based_dispatch(config, profiles(), pv_capacity_mw=3.0)
        rule = run_timeseries_power_flow(
            profiles(), pv, storage_config=config, storage_dispatch=rule_dispatch
        )
        optimized = optimize_storage_dispatch(config, profiles(), pv)
        optimized_ac = run_timeseries_power_flow(
            profiles(),
            pv,
            storage_config=config,
            storage_dispatch=optimized.dispatch,
            pv_curtailment_mw=optimized.pv_curtailment_mw,
        )
else:
    analysis = default_storage_analysis()
    config = analysis.config
    no_storage = analysis.no_storage
    rule_dispatch = analysis.rule_dispatch
    rule = analysis.rule_result
    optimized = analysis.optimized
    optimized_ac = analysis.optimized_result

comparison = pd.DataFrame(
    {
        "方案": ["无储能", "规则储能", "优化储能"],
        "网损/MWh": [
            no_storage.summary.active_loss_energy_mwh,
            rule.summary.active_loss_energy_mwh,
            optimized_ac.summary.active_loss_energy_mwh,
        ],
        "电压越限事件": [
            no_storage.summary.voltage_violation_events,
            rule.summary.voltage_violation_events,
            optimized_ac.summary.voltage_violation_events,
        ],
        "反送峰值/MW": [
            no_storage.summary.reverse_flow_peak_mw,
            rule.summary.reverse_flow_peak_mw,
            optimized_ac.summary.reverse_flow_peak_mw,
        ],
        "等效循环": [0, rule.summary.storage_equivalent_cycles, optimized_ac.summary.storage_equivalent_cycles],
    }
)
st.dataframe(comparison, width="stretch", hide_index=True)
left, right = st.columns(2)
with left:
    st.plotly_chart(storage_dispatch_figure(rule_dispatch.schedule), width="stretch")
with right:
    st.plotly_chart(storage_dispatch_figure(optimized.dispatch.schedule), width="stretch")
st.caption(f"HiGHS求解状态：{optimized.solver_message}；MIP gap={optimized.mip_gap:.2e}")
