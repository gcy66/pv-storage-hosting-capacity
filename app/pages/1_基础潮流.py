"""基础潮流与24小时时序分析。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page, default_timeseries
from src.visualization.charts import (
    branch_loading_figure,
    voltage_envelope_figure,
    voltage_profile_figure,
)


configure_page("基础潮流分析")
result = default_timeseries()
hour = st.slider("计算时刻", 0, 23, 12)
row = result.system.query("hour == @hour").iloc[0]
columns = st.columns(5)
columns[0].metric("最低电压", f"{row.min_voltage_pu:.4f} p.u.")
columns[1].metric("最高电压", f"{row.max_voltage_pu:.4f} p.u.")
columns[2].metric("网损", f"{row.active_loss_mw:.4f} MW")
columns[3].metric("主网交换", f"{row.grid_p_mw:.4f} MW")
columns[4].metric("越限节点", int(row.voltage_violation_count))

left, right = st.columns(2)
with left:
    st.plotly_chart(voltage_profile_figure(result.buses, hour), width="stretch")
with right:
    st.plotly_chart(branch_loading_figure(result.branches, hour), width="stretch")
st.plotly_chart(voltage_envelope_figure(result.system), width="stretch")

tab1, tab2, tab3 = st.tabs(["系统结果", "节点结果", "支路结果"])
with tab1:
    st.dataframe(result.system, width="stretch", hide_index=True)
with tab2:
    st.dataframe(result.buses.query("hour == @hour"), width="stretch", hide_index=True)
with tab3:
    st.dataframe(result.branches.query("hour == @hour"), width="stretch", hide_index=True)
