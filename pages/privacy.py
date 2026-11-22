from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]

st.title("Privacy Policy")
st.caption("Fake Social Media Account Detecting System · Last updated 22 November 2026")
st.markdown((APP_DIR / "PRIVACY_POLICY.md").read_text(encoding="utf-8"))
st.markdown("[Return to the account checker](https://fake-social-media-account-detecting-system.streamlit.app/)")
