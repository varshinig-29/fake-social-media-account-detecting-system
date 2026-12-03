
import streamlit as st
from supabase import create_client

try:
    supabase = create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )

    response = (
        supabase.table("detection_history")
        .select("id")
        .limit(1)
        .execute()
    )

    print("Supabase connection successful!")
    print("Database table is accessible.")

except Exception as e:
    print("Connection failed:", e)

