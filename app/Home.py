"""Streamlit系统概览页。"""

import sys
from pathlib import Path

# Streamlit Cloud把入口脚本所在的app目录加入sys.path；显式补入仓库根目录，
# 使app和src包在本地、云端以及直接页面访问时采用同一导入方式。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import baseline, configure_page, network
from src.visualization.charts import topology_figure


configure_page("配电网光伏承载力与储能优化平台")
result = baseline()
summary = result.summary
columns = st.columns(4)
columns[0].metric("节点/在运支路", "33 / 32")
columns[1].metric("基准最低电压", f"{summary.min_voltage_pu:.4f} p.u.")
columns[2].metric("基准有功网损", f"{summary.active_loss_mw:.4f} MW")
columns[3].metric("低压节点数", summary.voltage_violation_count)

left, right = st.columns([2, 1])
with left:
    st.plotly_chart(
        topology_figure(network(), result.buses.vm_pu),
        width="stretch",
    )
with right:
    st.subheader("当前默认场景")
    st.markdown(
        """
        - IEEE 33节点、12.66 kV、10 MVA基准
        - 24个整点，教学合成负荷/PV/电价
        - 光伏节点17、24、32，总容量3 MW
        - 默认储能节点24，0.5 MW/1.0 MWh
        - 电压范围0.95～1.05 p.u.
        - 随机场景固定种子2026
        """
    )
    st.warning("线路额定电流缺失，页面中的负载率是合成代理指标，不能作为真实过载结论。")

st.subheader("分析闭环")
st.code("配电网建模 → 时序潮流 → 光伏承载力 → 储能调度 → AC复核 → 选址场景 → 报告导出")
