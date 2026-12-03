
import streamlit as st
from supabase import create_client


# =====================================================
# CONFIGURATION
# =====================================================

APP_URL = (
    "https://fake-social-media-account-detecting-system.streamlit.app/"
)


# =====================================================
# SUPABASE CONNECTION
# =====================================================

def get_supabase_client():
    """Create or reuse the Supabase client."""

    if "supabase_client" not in st.session_state:

        try:
            url = st.secrets["SUPABASE_URL"].strip().rstrip("/")
            key = st.secrets["SUPABASE_KEY"].strip()

            if not url or not key:
                raise ValueError("Supabase URL or key is empty.")

            if not url.startswith("https://"):
                raise ValueError("Invalid Supabase project URL.")

            client = create_client(url, key)

            access_token = st.session_state.get("access_token")
            refresh_token = st.session_state.get("refresh_token")

            if access_token and refresh_token:
                try:
                    client.auth.set_session(
                        access_token,
                        refresh_token
                    )
                except Exception:
                    for session_key in [
                        "access_token",
                        "refresh_token",
                        "user_id",
                        "user_email"
                    ]:
                        st.session_state.pop(session_key, None)

            st.session_state["supabase_client"] = client

        except Exception as error:
            raise RuntimeError(
                f"Supabase connection failed: {error}"
            ) from error

    return st.session_state["supabase_client"]


# =====================================================
# ERROR HANDLING
# =====================================================

def get_auth_error_message(error):

    message = str(error).lower()

    if (
        "too many" in message
        or "rate limit" in message
        or "email rate limit" in message
        or "429" in message
    ):
        return (
            "Supabase registration or email rate limit reached. "
            "Please wait before trying again. "
            "Do not repeatedly register."
        )

    if (
        "already registered" in message
        or "user already exists" in message
        or "duplicate key" in message
    ):
        return (
            "This email may already be registered. "
            "Please try logging in or confirm your existing account."
        )

    if "invalid login credentials" in message:
        return "Incorrect email or password."

    if "email not confirmed" in message:
        return (
            "Your email is not confirmed yet. "
            "Please open the latest confirmation email."
        )

    if "weak password" in message:
        return "Please choose a stronger password."

    return str(error)


# =====================================================
# STORE USER SESSION
# =====================================================

def _store_session(session):
    """Store authenticated user session."""

    if not session or not session.user:
        raise ValueError("Invalid authentication session.")

    st.session_state["access_token"] = session.access_token
    st.session_state["refresh_token"] = session.refresh_token
    st.session_state["user_id"] = str(session.user.id)
    st.session_state["user_email"] = session.user.email


# =====================================================
# USER REGISTRATION
# =====================================================

def register_user(email, password):
    """Register a user with the correct confirmation redirect."""

    email = (email or "").strip().lower()

    if not email or not password:
        raise ValueError("Email and password are required.")

    if len(password) < 8:
        raise ValueError(
            "Password must contain at least 8 characters."
        )

    client = get_supabase_client()

    try:
        response = client.auth.sign_up({
            "email": email,
            "password": password,
            "options": {
                "email_redirect_to": APP_URL
            }
        })

        if response.session:
            _store_session(response.session)

        return response

    except Exception as error:
        raise ValueError(
            get_auth_error_message(error)
        ) from error


# =====================================================
# RESEND CONFIRMATION EMAIL
# =====================================================

def resend_confirmation_email(email):
    """Resend signup confirmation with the correct redirect URL."""

    email = (email or "").strip().lower()

    if not email:
        raise ValueError("Please enter your email address.")

    client = get_supabase_client()

    try:
        response = client.auth.resend({
            "type": "signup",
            "email": email,
            "options": {
                "email_redirect_to": APP_URL
            }
        })

        return response

    except Exception as error:
        raise ValueError(
            get_auth_error_message(error)
        ) from error


# =====================================================
# USER LOGIN
# =====================================================

def login_user(email, password):
    """Log in an existing user."""

    email = (email or "").strip().lower()

    if not email or not password:
        raise ValueError("Enter your email and password.")

    client = get_supabase_client()

    try:
        response = client.auth.sign_in_with_password({
            "email": email,
            "password": password
        })

        if not response.session:
            raise ValueError(
                "No active session returned. "
                "Please verify your email and try again."
            )

        _store_session(response.session)

        return response

    except Exception as error:
        raise ValueError(
            get_auth_error_message(error)
        ) from error


# =====================================================
# CURRENT USER
# =====================================================

def get_current_user():
    """Return current authenticated user ID."""

    return st.session_state.get("user_id")


def get_current_user_email():
    """Return current user's email."""

    return st.session_state.get("user_email")


# =====================================================
# USER LOGOUT
# =====================================================

def logout_user():
    """Sign out and clear session information."""

    client = st.session_state.get("supabase_client")

    if client:
        try:
            client.auth.sign_out()
        except Exception:
            pass

    session_keys = [
        "supabase_client",
        "access_token",
        "refresh_token",
        "user_id",
        "user_email"
    ]

    for key in session_keys:
        st.session_state.pop(key, None)


# =====================================================
# SAVE DETECTION HISTORY
# =====================================================

def save_detection(record):
    """Save a scan belonging to the current user."""

    user_id = get_current_user()

    if not user_id:
        raise ValueError("Please log in before saving a scan.")

    required_fields = [
        "username",
        "platform",
        "result",
        "confidence",
        "followers",
        "following",
        "posts",
        "account_age_days"
    ]

    missing = [
        field for field in required_fields
        if field not in record
    ]

    if missing:
        raise ValueError(
            f"Missing scan information: {missing}"
        )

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

    client = get_supabase_client()

    try:
        response = (
            client.table("scan_history")
            .insert(data)
            .execute()
        )

        return response.data

    except Exception as error:
        raise RuntimeError(
            f"Could not save scan history: {error}"
        ) from error


# =====================================================
# GET DETECTION HISTORY
# =====================================================

def get_detection_history():
    """Retrieve only the current user's scan history."""

    user_id = get_current_user()

    if not user_id:
        return []

    client = get_supabase_client()

    try:
        response = (
            client.table("scan_history")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )

        return response.data or []

    except Exception as error:
        raise RuntimeError(
            f"Could not retrieve scan history: {error}"
        ) from error


# =====================================================
# DELETE DETECTION HISTORY
# =====================================================

def delete_detection_history():
    """Delete only the current user's scan history."""

    user_id = get_current_user()

    if not user_id:
        raise ValueError("Please log in first.")

    client = get_supabase_client()

    try:
        response = (
            client.table("scan_history")
            .delete()
            .eq("user_id", user_id)
            .execute()
        )

        return response.data

    except Exception as error:
        raise RuntimeError(
            f"Could not delete scan history: {error}"
        ) from error
