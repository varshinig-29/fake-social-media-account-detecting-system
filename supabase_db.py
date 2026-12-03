
import streamlit as st
from supabase import create_client


def get_supabase_client():
    """Create or reuse the current user's Supabase client."""

    if "supabase_client" not in st.session_state:
        url = st.secrets["SUPABASE_URL"]
        key = st.secrets["SUPABASE_KEY"]

        client = create_client(url, key)

        access_token = st.session_state.get("access_token")
        refresh_token = st.session_state.get("refresh_token")

        if access_token and refresh_token:
            client.auth.set_session(
                access_token,
                refresh_token
            )

        st.session_state.supabase_client = client

    return st.session_state.supabase_client


def register_user(email, password):
    client = get_supabase_client()

    response = client.auth.sign_up({
        "email": email,
        "password": password
    })

    if response.session:
        _store_session(response.session)

    return response


def login_user(email, password):
    client = get_supabase_client()

    response = client.auth.sign_in_with_password({
        "email": email,
        "password": password
    })

    if not response.session:
        raise ValueError("Login did not return an active session.")

    _store_session(response.session)

    return response


def _store_session(session):
    st.session_state.access_token = session.access_token
    st.session_state.refresh_token = session.refresh_token
    st.session_state.user_id = session.user.id
    st.session_state.user_email = session.user.email


def logout_user():
    client = st.session_state.get("supabase_client")

    if client:
        try:
            client.auth.sign_out()
        except Exception:
            pass

    for key in [
        "supabase_client",
        "access_token",
        "refresh_token",
        "user_id",
        "user_email"
    ]:
        st.session_state.pop(key, None)


def get_current_user():
    return st.session_state.get("user_id")


def save_detection(record):
    """Save one detection for the currently logged-in user."""

    user_id = get_current_user()

    if not user_id:
        raise ValueError("Please log in before saving a scan.")

    client = get_supabase_client()

    data = {
        "user_id": user_id,
        "username": str(record["username"]),
        "platform": str(record["platform"]),
        "result": str(record["result"]),
        "confidence": float(record["confidence"]),
        "followers": int(record["followers"]),
        "following": int(record["following"]),
        "posts": int(record["posts"]),
        "account_age_days": int(record["account_age_days"])
    }

    response = (
        client.table("scan_history")
        .insert(data)
        .execute()
    )

    return response.data


def get_detection_history():
    """Return only the current user's scans."""

    user_id = get_current_user()

    if not user_id:
        return []

    client = get_supabase_client()

    response = (
        client.table("scan_history")
        .select("*")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )

    return response.data or []


def delete_detection_history():
    """Delete only the current user's scan records."""

    user_id = get_current_user()

    if not user_id:
        raise ValueError("Please log in first.")

    client = get_supabase_client()

    response = (
        client.table("scan_history")
        .delete()
        .eq("user_id", user_id)
        .execute()
    )

    return response.data
