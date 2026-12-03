
import streamlit as st
from supabase import create_client
from supabase import Client
from datetime import datetime, timezone

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="SocialShield - Supabase Test",
    page_icon="🛡️",
    layout="centered"
)

# -----------------------------------------
# CUSTOM CSS
# -----------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071525, #102b3a, #172554);
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.success-box {
    background: #123d32;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #22c55e;
}

.error-box {
    background: #451d28;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #ef4444;
}

.info-box {
    background: #17334a;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# TITLE
# -----------------------------------------

st.title("🛡️ SocialShield")
st.subheader("Supabase Database Connection Test")

st.write(
    "Test the connection between your SocialShield "
    "application and Supabase database."
)

st.divider()

# -----------------------------------------
# SUPABASE CONNECTION
# -----------------------------------------

@st.cache_resource
def get_supabase_client() -> Client:

    supabase_url = st.secrets["SUPABASE_URL"]
    supabase_key = st.secrets["SUPABASE_KEY"]

    return create_client(
        supabase_url,
        supabase_key
    )


# -----------------------------------------
# TEST CONNECTION BUTTON
# -----------------------------------------

if st.button("Connect to Supabase", use_container_width=True):

    try:

        with st.spinner("Connecting to Supabase..."):

            supabase = get_supabase_client()

            response = (
                supabase
                .table("scan_history")
                .select("id")
                .limit(1)
                .execute()
            )

        st.success("Supabase connection successful!")

        st.markdown("""
        <div class="success-box">
            <h4>Database Connected</h4>
            <p>Your application can access the scan_history table.</p>
        </div>
        """, unsafe_allow_html=True)

        st.write("**Table:** scan_history")
        st.write("**Connection:** Successful")
        st.write("**Checked at:**", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))

        st.write("**Returned records:**", len(response.data))

    except KeyError as e:

        st.error(f"Missing configuration: {e}")

        st.info(
            "Check whether SUPABASE_URL and SUPABASE_KEY "
            "are configured in .streamlit/secrets.toml."
        )

    except Exception as e:

        st.error("Supabase connection failed.")

        st.markdown(
            f'<div class="error-box">Error: {str(e)}</div>',
            unsafe_allow_html=True
        )

# -----------------------------------------
# DATABASE INFORMATION
# -----------------------------------------

st.divider()

st.subheader("Database Information")

st.markdown("""
<div class="info-box">
    <b>Project:</b> SocialShield<br><br>
    <b>Database:</b> Supabase PostgreSQL<br><br>
    <b>Table:</b> scan_history<br><br>
    <b>Purpose:</b> Store fake social media account detection history.
</div>
""", unsafe_allow_html=True)

st.caption(
    "SocialShield | Fake Social Media Account Detection System"
)
