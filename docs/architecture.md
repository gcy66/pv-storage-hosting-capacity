# 系统架构

```mermaid
flowchart LR
    A["数据层<br/>IEEE 33节点<br/>24h合成负荷/PV/电价<br/>固定种子场景"]
    B["模型层<br/>AC潮流<br/>光伏与储能SOC<br/>统一指标"]
    C["算法层<br/>承载力二分搜索<br/>规则调度与MILP<br/>选址定容网格搜索"]
    D["校验层<br/>pandapower AC复核<br/>功率/SOC/约束检查<br/>pytest回归测试"]
    E["应用层<br/>Streamlit 6页平台<br/>Plotly交互图表<br/>参数与异常处理"]
    F["交付层<br/>CSV与关键图表<br/>模型/实验文档<br/>简历与面试材料"]
    A --> B --> C --> D
    C --> E --> F
    D --> E
```

![系统架构图](../outputs/figures/system_architecture.png)
