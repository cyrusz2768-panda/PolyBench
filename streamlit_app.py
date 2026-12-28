"""Community Cloud entrypoint. No database, data source settings or model calls."""

import streamlit as st

from dashboard import show

st.set_page_config(page_title="PolyBench · 只读演示", layout="wide")
st.set_option("client.showErrorDetails", "none")
st.sidebar.title("PolyBench")
st.sidebar.caption("公开只读演示")
try:
    show(None, locked=True)
except (OSError, ValueError, KeyError, TypeError):
    st.error("无法验证公开演示数据，请稍后再试。")
