from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]

st.title("Data Deletion Instructions")
st.caption("Fake Social Media Account Detecting System")
st.markdown((APP_DIR / "DATA_DELETION.md").read_text(encoding="utf-8"))
st.markdown("[Return to the account checker](https://fake-social-media-account-detecting-system.streamlit.app/)")
