"""Dashboard do Limiar (spec 009). Rodar com: streamlit run src/limiar/dashboard/app.py"""

import streamlit as st

from limiar.dashboard.pages import page_about, page_live, page_results

st.set_page_config(page_title="Limiar", page_icon="🔎", layout="wide")
st.navigation([
    st.Page(page_live, title="Ao vivo", icon="📡", default=True),
    st.Page(page_results, title="Resultados", icon="📊", url_path="resultados"),
    st.Page(page_about, title="Sobre", icon="ℹ️", url_path="sobre"),
]).run()
