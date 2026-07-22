"""结果与分析报告导出。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import configure_page


configure_page("报告导出")
root = ROOT
output_root = root / "outputs"
csv_files = sorted(output_root.glob("stage*/*.csv"))
figure_files = sorted((output_root / "figures").glob("*.png"))

st.subheader("可复现实验CSV")
if not csv_files:
    st.warning("尚未生成输出文件，请先运行对应阶段脚本。")
for path in csv_files:
    relative = path.relative_to(root)
    with st.expander(str(relative)):
        data = path.read_bytes()
        st.download_button(
            "下载CSV",
            data=data,
            file_name=path.name,
            mime="text/csv",
            key=str(relative),
        )

st.subheader("分析文档")
documents = (
    (root / "docs" / "experiment.md", "实验报告"),
    (root / "docs" / "model.md", "数学模型"),
    (root / "docs" / "architecture.md", "系统架构"),
    (root / "docs" / "resume.md", "简历材料"),
    (root / "docs" / "interview.md", "面试问答"),
)
for path, label in documents:
    if path.exists():
        st.download_button(
            f"下载{label}",
            data=path.read_bytes(),
            file_name=path.name,
            mime="text/markdown",
        )

st.subheader("结果图表")
for path in figure_files:
    st.image(str(path), caption=path.stem, use_container_width=True)
    st.download_button(
        f"下载 {path.name}",
        data=path.read_bytes(),
        file_name=path.name,
        mime="image/png",
        key=f"figure-{path.name}",
    )

st.info("导出内容包含标准算例和教学合成数据；请勿将其描述为真实供电公司运行数据。")
