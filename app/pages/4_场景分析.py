"""固定日前调度的多场景评估。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page, profiles
from src.optimization.storage_dispatch import optimize_storage_dispatch
from src.pv.model import default_pv_installations
from src.scenarios.evaluation import evaluate_dispatch_scenarios
from src.scenarios.generator import generate_scenarios
from src.storage.model import StorageConfig


configure_page("场景分析")
seed = st.number_input("随机种子", min_value=0, value=2026, step=1)
bus = st.selectbox("储能节点", [17, 24, 32], index=1)
power = st.select_slider("储能功率/MW", options=[0.25, 0.5], value=0.25)
energy = st.select_slider("储能容量/MWh", options=[0.5, 1.0], value=1.0)

if st.button("运行6类场景", type="primary"):
    config = StorageConfig(bus_id=bus, rated_power_mw=power, rated_energy_mwh=energy)
    pv = default_pv_installations()
    with st.spinner("正在生成场景并执行多场景AC潮流…"):
        optimized = optimize_storage_dispatch(config, profiles(), pv)
        table = evaluate_dispatch_scenarios(
            generate_scenarios(profiles(), seed=int(seed)),
            config,
            optimized.dispatch,
            pv,
            optimized.pv_curtailment_mw,
        )
    st.dataframe(table, width="stretch", hide_index=True)
    st.subheader("场景约束违背")
    st.bar_chart(table.set_index("scenario").constraint_violation_count)
    risky = table[table.constraint_violation_count > 0]
    if risky.empty:
        st.success("当前6类场景均未出现相对电压或0.5 MW反送约束违背。")
    else:
        st.warning("存在约束违背场景，日前调度需要增加安全裕度或实时修正。")
else:
    st.info("随机误差使用固定种子复现；场景概率未标定，因此结果不是概率风险。")
