"""Streamlit页面共享的缓存计算和格式设置。"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from src.network.ieee33 import build_ieee33_network
from src.network.power_flow import run_base_power_flow
from src.network.timeseries import run_timeseries_power_flow
from src.optimization.storage_dispatch import optimize_storage_dispatch
from src.pv.model import default_pv_installations
from src.pv.profiles import load_synthetic_profiles
from src.storage.model import StorageConfig
from src.storage.rule_dispatch import build_rule_based_dispatch


@dataclass(frozen=True)
class DefaultAnalysis:
    profiles: object
    pv: object
    config: StorageConfig
    no_storage: object
    rule_dispatch: object
    rule_result: object
    optimized: object
    optimized_result: object


def configure_page(title: str) -> None:
    st.set_page_config(page_title=title, page_icon="⚡", layout="wide")
    st.title(title)
    st.caption("教学标准算例与合成时序数据；所有结果均来自当前项目代码计算。")


@st.cache_data(show_spinner=False)
def profiles():
    return load_synthetic_profiles()


@st.cache_resource(show_spinner=False)
def network():
    return build_ieee33_network()


@st.cache_data(show_spinner=False)
def baseline():
    return run_base_power_flow(build_ieee33_network())


@st.cache_data(show_spinner="正在计算24小时潮流…")
def default_timeseries():
    return run_timeseries_power_flow(profiles(), default_pv_installations())


@st.cache_data(show_spinner="正在求解储能方案并执行AC复核…")
def default_storage_analysis() -> DefaultAnalysis:
    profile_data = profiles()
    pv = default_pv_installations()
    config = StorageConfig()
    no_storage = run_timeseries_power_flow(profile_data, pv)
    rule_dispatch = build_rule_based_dispatch(config, profile_data, pv_capacity_mw=3.0)
    rule_result = run_timeseries_power_flow(
        profile_data,
        pv,
        storage_config=config,
        storage_dispatch=rule_dispatch,
    )
    optimized = optimize_storage_dispatch(config, profile_data, pv)
    optimized_result = run_timeseries_power_flow(
        profile_data,
        pv,
        storage_config=config,
        storage_dispatch=optimized.dispatch,
        pv_curtailment_mw=optimized.pv_curtailment_mw,
    )
    return DefaultAnalysis(
        profile_data,
        pv,
        config,
        no_storage,
        rule_dispatch,
        rule_result,
        optimized,
        optimized_result,
    )

