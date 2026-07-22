"""与Streamlit解耦的Plotly图表函数。"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pandapower as pp


def topology_figure(
    net: pp.pandapowerNet,
    voltage_by_bus: pd.Series | None = None,
) -> go.Figure:
    """绘制含断开联络线的33节点拓扑。"""

    graph = nx.Graph()
    graph.add_nodes_from(int(bus) for bus in net.bus.index)
    active = net.line[net.line.in_service.astype(bool)]
    graph.add_edges_from(
        active[["from_bus", "to_bus"]].itertuples(index=False, name=None)
    )
    positions = nx.spring_layout(graph, seed=33, k=0.65)
    figure = go.Figure()
    for in_service, style, color in (
        (True, "solid", "#64748b"),
        (False, "dash", "#cbd5e1"),
    ):
        subset = net.line[net.line.in_service.astype(bool) == in_service]
        x: list[float | None] = []
        y: list[float | None] = []
        for row in subset.itertuples():
            start = positions[int(row.from_bus)]
            end = positions[int(row.to_bus)]
            x.extend([start[0], end[0], None])
            y.extend([start[1], end[1], None])
        figure.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line={"color": color, "width": 2, "dash": style},
                name="在运支路" if in_service else "断开联络线",
                hoverinfo="skip",
            )
        )
    buses = list(net.bus.index.astype(int))
    values = (
        voltage_by_bus.reindex(buses).to_numpy()
        if voltage_by_bus is not None
        else np.ones(len(buses))
    )
    figure.add_trace(
        go.Scatter(
            x=[positions[bus][0] for bus in buses],
            y=[positions[bus][1] for bus in buses],
            mode="markers+text",
            text=[str(bus) for bus in buses],
            textposition="top center",
            marker={
                "size": 12,
                "color": values,
                "colorscale": "RdYlGn",
                "cmin": 0.90,
                "cmax": 1.05,
                "showscale": voltage_by_bus is not None,
                "colorbar": {"title": "电压/p.u."},
                "line": {"width": 1, "color": "white"},
            },
            name="节点",
            customdata=values,
            hovertemplate="节点%{text}<br>电压%{customdata:.4f} p.u.<extra></extra>",
        )
    )
    figure.update_layout(
        height=520,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis={"visible": False},
        yaxis={"visible": False},
        legend={"orientation": "h"},
        title="IEEE 33节点拓扑（代码采用0基索引）",
    )
    return figure


def voltage_profile_figure(bus_results: pd.DataFrame, hour: int) -> go.Figure:
    data = bus_results[bus_results.hour == hour]
    figure = px.line(data, x="bus_id", y="vm_pu", markers=True)
    figure.add_hrect(y0=0.95, y1=1.05, fillcolor="green", opacity=0.08, line_width=0)
    figure.add_hline(y=0.95, line_dash="dash", line_color="#dc2626")
    figure.add_hline(y=1.05, line_dash="dash", line_color="#dc2626")
    figure.update_layout(title=f"{hour}时节点电压", xaxis_title="节点", yaxis_title="电压/p.u.")
    return figure


def voltage_envelope_figure(system_results: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=system_results.hour, y=system_results.min_voltage_pu, name="最低电压"))
    figure.add_trace(go.Scatter(x=system_results.hour, y=system_results.max_voltage_pu, name="最高电压"))
    figure.add_hline(y=0.95, line_dash="dash", line_color="#dc2626")
    figure.add_hline(y=1.05, line_dash="dash", line_color="#dc2626")
    figure.update_layout(title="24小时电压包络", xaxis_title="时刻/h", yaxis_title="电压/p.u.")
    return figure


def branch_loading_figure(branch_results: pd.DataFrame, hour: int) -> go.Figure:
    data = branch_results[branch_results.hour == hour].dropna(subset=["proxy_loading_percent"])
    figure = px.bar(data, x="branch_id", y="proxy_loading_percent")
    figure.add_hline(y=100, line_dash="dash", line_color="#dc2626")
    figure.update_layout(title=f"{hour}时支路代理负载率", xaxis_title="支路", yaxis_title="代理负载率/%")
    return figure


def storage_dispatch_figure(schedule: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    figure.add_bar(x=schedule.hour, y=-schedule.charge_mw, name="充电功率")
    figure.add_bar(x=schedule.hour, y=schedule.discharge_mw, name="放电功率")
    figure.add_trace(
        go.Scatter(
            x=schedule.hour,
            y=schedule.soc_end,
            name="SOC",
            yaxis="y2",
            mode="lines+markers",
        )
    )
    figure.update_layout(
        title="储能充放电与SOC",
        barmode="relative",
        xaxis_title="时刻/h",
        yaxis={"title": "功率/MW"},
        yaxis2={"title": "SOC", "overlaying": "y", "side": "right", "range": [0, 1]},
    )
    return figure


def comparison_bar_figure(table: pd.DataFrame, metric: str, title: str) -> go.Figure:
    return px.bar(table, x=table.columns[0], y=metric, title=title)

