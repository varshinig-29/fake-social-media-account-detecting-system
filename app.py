
from pathlib import Path
import time
import re

import pandas as pd
import streamlit as st

from train_model import load_or_train_model
from features import build_features, MODEL_FEATURES

from supabase_db import (
    register_user,
    login_user,
    logout_user,
    get_current_user,
    save_detection,
    get_detection_history,
    delete_detection_history,
    resend_confirmation_email
)


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fake_detector_pipeline.pkl"

st.set_page_config(
    page_title="SocialShield",
    page_icon="🛡️",
    layout="wide"
)

if "registration_attempt_time" not in st.session_state:
    st.session_state.registration_attempt_time = 0.0


# =====================================================
# DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(28,120,120,.22), transparent 28%),
        radial-gradient(circle at 88% 18%, rgba(98,73,180,.22), transparent 30%),
        linear-gradient(135deg,#07111f,#101b2c,#091421);
    color: #edf5ff;
}

[data-testid="stSidebar"] {
    background: #0b1726;
    border-right: 1px solid #26384e;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
    color: #f5f9ff;
}

.hero {
    padding: 28px 30px;
    border: 1px solid #29465b;
    border-radius: 22px;
    background: linear-gradient(120deg, rgba(18,50,66,.92), rgba(30,34,67,.88));
    margin-bottom: 22px;
}

.hero p {
    color: #b7c8dc;
}

.metric-card {
    padding: 18px;
    border-radius: 16px;
    background: rgba(17,34,53,.88);
    border: 1px solid #294157;
    min-height: 110px;
}

.metric-label {
    color: #9db2c9;
    font-size: .82rem;
}

.metric-value {
    color: #f4f8ff;
    font-size: 1.25rem;
    font-weight: 700;
    overflow-wrap: anywhere;
}

div.stButton > button,
div.stFormSubmitButton > button {
    border-radius: 12px;
    border: 0;
    background: linear-gradient(90deg,#21b6a8,#5478e8);
    color: white;
    font-weight: 700;
    padding: .65rem 1.2rem;
}

div[data-testid="stForm"] {
    background: rgba(14,29,46,.72);
    padding: 20px;
    border: 1px solid #294157;
    border-radius: 18px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL
# =====================================================

@st.cache_resource
def get_model():

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    loaded_model = load_or_train_model(MODEL_PATH)

    for method in ["predict", "predict_proba"]:
        if not callable(getattr(loaded_model, method, None)):
            raise TypeError(f"Model is missing {method}().")

    if not hasattr(loaded_model, "classes_"):
        raise TypeError("Model does not contain classes_.")

    if len(loaded_model.classes_) < 2:
        raise ValueError("Model must contain at least two classes.")

    if (
        hasattr(loaded_model, "n_features_in_")
        and loaded_model.n_features_in_ != len(MODEL_FEATURES)
    ):
        raise ValueError(
            "Model feature count does not match MODEL_FEATURES."
        )

    return loaded_model


def is_suspicious_prediction(value):

    normalized = str(value).strip().lower()

    return normalized in {
        "1",
        "fake",
        "suspicious",
        "potentially suspicious",
        "potentially_suspicious"
    }


# =====================================================
# AUTHENTICATION ERROR HANDLING
# =====================================================

def show_auth_error(error, action="Registration"):

    message = str(error)
    lower_message = message.lower()

    if (
        "security purposes" in lower_message
        or ("after" in lower_message and "seconds" in lower_message)
        or "rate limit" in lower_message
        or "too many requests" in lower_message
        or "too many" in lower_message
        or "429" in lower_message
    ):

        match = re.search(
            r"(\d+)\s*seconds?",
            message,
            re.IGNORECASE
        )

        if match:
            wait_seconds = int(match.group(1))

            st.error(
                f"Supabase temporarily limited {action.lower()} requests. "
                f"Please wait at least {wait_seconds} seconds before trying again."
            )
        else:
            st.error(
                f"Too many {action.lower()} attempts. "
                "Please wait before trying again. "
                "Do not repeatedly submit requests."
            )

    elif "email not confirmed" in lower_message:

        st.warning(
            "Your account exists, but your email is not confirmed. "
            "Use the Resend Confirmation Email section below."
        )

    else:
        st.error(f"{action} failed: {message}")


# =====================================================
# LOGIN / REGISTER / EMAIL VERIFICATION
# =====================================================

def authentication_page():

    st.markdown("""
    <div class="hero">
        <h1>🛡️ Welcome to SocialShield</h1>
        <p>
        Sign in or create an account to analyze profiles
        and save your scan history.
        </p>
    </div>
    """, unsafe_allow_html=True)

    login_tab, register_tab = st.tabs(
        ["Login", "Create account"]
    )

    # -------------------------------------------------
    # LOGIN
    # -------------------------------------------------

    with login_tab:

        with st.form("login_form"):

            email = st.text_input(
                "Email address",
                key="login_email"
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            login_submit = st.form_submit_button(
                "Login",
                use_container_width=True
            )

        if login_submit:

            if not email.strip() or not password:
                st.error("Enter your email and password.")

            else:

                try:
                    with st.spinner("Logging in..."):

                        login_user(
                            email.strip(),
                            password
                        )

                    st.success("Login successful!")
                    st.rerun()

                except Exception as error:
                    show_auth_error(error, "Login")

    # -------------------------------------------------
    # REGISTRATION
    # -------------------------------------------------

    with register_tab:

        with st.form("register_form"):

            new_email = st.text_input(
                "Email address",
                key="register_email"
            )

            new_password = st.text_input(
                "Password",
                type="password",
                key="register_password"
            )

            confirm_password = st.text_input(
                "Confirm password",
                type="password"
            )

            elapsed = (
                time.time()
                - st.session_state.registration_attempt_time
            )

            remaining = max(
                0,
                int(60 - elapsed + 0.99)
            )

            register_submit = st.form_submit_button(
                "Create account",
                use_container_width=True,
                disabled=remaining > 0
            )

        if remaining > 0:
            st.info(
                f"Please wait {remaining} seconds before another "
                "registration attempt."
            )

        if register_submit:

            if not new_email.strip() or not new_password:
                st.error(
                    "Enter an email address and password."
                )

            elif new_password != confirm_password:
                st.error("The passwords do not match.")

            elif len(new_password) < 8:
                st.error(
                    "Use a password with at least 8 characters."
                )

            else:

                st.session_state.registration_attempt_time = time.time()

                try:

                    with st.spinner(
                        "Creating your SocialShield account..."
                    ):

                        response = register_user(
                            new_email.strip(),
                            new_password
                        )

                    if response.session:

                        st.success(
                            "Account created. You are now logged in."
                        )

                        st.rerun()

                    else:

                        st.success(
                            "Account created successfully. "
                            "Please confirm your email before logging in."
                        )

                        st.info(
                            "Open the Resend Confirmation Email section "
                            "below if you need another confirmation email."
                        )

                except Exception as error:
                    show_auth_error(error, "Registration")

    # -------------------------------------------------
    # RESEND CONFIRMATION EMAIL
    # -------------------------------------------------

    st.divider()

    st.subheader("📧 Email Verification")

    st.write(
        "Already created an account but haven't confirmed "
        "your email? You can request a new confirmation email here."
    )

    st.info(
        "Enter the same email address you used when creating "
        "your SocialShield account."
    )

    with st.form("resend_confirmation_form"):

        resend_email = st.text_input(
            "Registered email address",
            key="resend_email",
            placeholder="Enter your registered email"
        )

        resend_submit = st.form_submit_button(
            "Resend Confirmation Email",
            use_container_width=True
        )

    if resend_submit:

        if not resend_email.strip():

            st.error("Please enter your registered email address.")

        else:

            try:

                with st.spinner(
                    "Requesting confirmation email..."
                ):

                    resend_confirmation_email(
                        resend_email.strip()
                    )

                st.success(
                    "Your confirmation request was submitted. "
                    "Check your inbox and Spam/Junk folder."
                )

                st.info(
                    "If no email arrives, wait before trying again. "
                    "Supabase may temporarily limit email requests."
                )

            except Exception as error:

                show_auth_error(
                    error,
                    "Email confirmation"
                )


# =====================================================
# REQUIRE LOGIN
# =====================================================

if not get_current_user():

    authentication_page()
    st.stop()


# =====================================================
# LOAD MODEL
# =====================================================

try:

    model = get_model()

except Exception as error:

    st.error(
        f"Model loading or training failed: {error}"
    )

    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🛡️ SocialShield")

st.sidebar.caption(
    "AI-Based Fake Social Media Account Detection"
)

st.sidebar.write(
    f"Logged in: {st.session_state.get('user_email', 'User')}"
)

page = st.sidebar.radio(
    "Navigation",
    ["Account checker", "History", "About"]
)

if st.sidebar.button(
    "Logout",
    use_container_width=True
):

    logout_user()
    st.rerun()


# =====================================================
# ACCOUNT CHECKER
# =====================================================

if page == "Account checker":

    st.markdown("""
    <div class="hero">
        <h1>Social Media Account Analyzer</h1>
        <p>
        Analyze public profile characteristics and estimate
        whether an account appears suspicious.
        </p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns(
        [1.35, 0.85],
        gap="large"
    )

    with left:

        st.subheader("Enter Account Information")

        with st.form("profile_form"):

            username = st.text_input(
                "Username",
                placeholder="example_user"
            )

            platform = st.selectbox(
                "Select Platform",
                ["Instagram", "X", "Facebook", "YouTube", "Other"]
            )

            col1, col2 = st.columns(2)

            with col1:

                followers = st.number_input(
                    "Followers",
                    min_value=0,
                    max_value=1_000_000_000,
                    value=250,
                    step=10
                )

                posts = st.number_input(
                    "Posts / uploads",
                    min_value=0,
                    max_value=100_000_000,
                    value=35
                )

                account_age_days = st.number_input(
                    "Account age (days)",
                    min_value=0,
                    max_value=50_000,
                    value=400
                )

            with col2:

                following = st.number_input(
                    "Following",
                    min_value=0,
                    max_value=1_000_000_000,
                    value=300,
                    step=10
                )

                bio = st.text_area(
                    "Bio / description",
                    max_chars=500,
                    placeholder="Enter public profile bio"
                )

                has_profile_pic = st.selectbox(
                    "Profile picture present?",
                    ["Yes", "No"]
                )

                is_verified = st.selectbox(
                    "Verified badge?",
                    ["No", "Yes"]
                )

            submitted = st.form_submit_button(
                "🔍 Analyze Account",
                use_container_width=True
            )

    with right:

        st.subheader("What is checked?")

        st.info("👤 Profile completeness")
        st.info("📊 Account activity")
        st.info("👥 Follower and following patterns")
        st.info("📅 Account age")
        st.info("🔎 Username characteristics")

        st.warning(
            "Enter only public, non-sensitive information. "
            "Never enter passwords or private messages."
        )

    if submitted:

        if not username.strip():

            st.error("Please enter a username.")

        else:

            try:

                raw = {
                    "username": username.strip(),
                    "followers": int(followers),
                    "following": int(following),
                    "posts": int(posts),
                    "account_age_days": int(account_age_days),
                    "bio": bio.strip(),
                    "has_profile_pic": int(
                        has_profile_pic == "Yes"
                    ),
                    "is_verified": int(
                        is_verified == "Yes"
                    )
                }

                features = build_features(raw)

                if not isinstance(features, dict):
                    raise TypeError(
                        "build_features() must return a dictionary."
                    )

                missing = [
                    feature
                    for feature in MODEL_FEATURES
                    if feature not in features
                ]

                if missing:
                    raise ValueError(
                        f"Missing model features: {missing}"
                    )

                X = pd.DataFrame(
                    [[features[name] for name in MODEL_FEATURES]],
                    columns=MODEL_FEATURES
                ).apply(
                    pd.to_numeric,
                    errors="raise"
                )

                prediction = model.predict(X)[0]

                probabilities = model.predict_proba(X)[0]

                classes = list(model.classes_)

                class_index = classes.index(prediction)

                confidence = (
                    float(probabilities[class_index]) * 100
                )

                suspicious = is_suspicious_prediction(prediction)

                label = (
                    "Potentially suspicious"
                    if suspicious
                    else "Likely genuine"
                )

                st.divider()
                st.subheader("Analysis Result")

                a, b, c = st.columns(3)

                with a:

                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">Estimated Result</div>
                            <div class="metric-value">{label}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with b:

                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">Model Confidence</div>
                            <div class="metric-value">{confidence:.1f}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with c:

                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">Platform</div>
                            <div class="metric-value">{platform}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.write("### Feature Summary")

                st.dataframe(
                    pd.DataFrame([features]),
                    use_container_width=True,
                    hide_index=True
                )

                st.write("### Prediction Confidence")

                st.progress(
                    max(
                        0.0,
                        min(confidence / 100, 1.0)
                    )
                )

                st.warning(
                    "This is an educational estimate based on synthetic "
                    "training data. It cannot prove that an account is fake "
                    "or genuine. Model confidence is not verified accuracy."
                )

                # -------------------------------------
                # SAVE TO SUPABASE
                # -------------------------------------

                try:

                    with st.spinner(
                        "Saving scan to your history..."
                    ):

                        save_detection({
                            "username": username.strip(),
                            "platform": platform,
                            "result": label,
                            "confidence": round(confidence, 2),
                            "followers": int(followers),
                            "following": int(following),
                            "posts": int(posts),
                            "account_age_days": int(account_age_days)
                        })

                    st.success(
                        "Scan saved to your Supabase history."
                    )

                except Exception as save_error:

                    st.error(
                        "Prediction completed, but the scan could not "
                        f"be saved to Supabase: {save_error}"
                    )

            except Exception as error:

                st.error(
                    "An error occurred during prediction."
                )

                st.exception(error)


# =====================================================
# HISTORY
# =====================================================

elif page == "History":

    st.markdown("""
    <div class="hero">
        <h1>Analysis History</h1>
        <p>View the scans saved under your account.</p>
    </div>
    """, unsafe_allow_html=True)

    try:

        history = get_detection_history()

        if history:

            history_df = pd.DataFrame(history)

            display_columns = [
                column
                for column in [
                    "username",
                    "platform",
                    "result",
                    "confidence",
                    "followers",
                    "following",
                    "posts",
                    "account_age_days",
                    "created_at"
                ]
                if column in history_df.columns
            ]

            st.dataframe(
                history_df[display_columns],
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                f"Total scans: {len(history_df)}"
            )

            if st.button("Delete my scan history"):

                try:

                    delete_detection_history()

                    st.success(
                        "Your scan history was deleted."
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Could not delete history: {error}"
                    )

        else:

            st.info(
                "You have not saved any scans yet."
            )

    except Exception as error:

        st.error(
            f"Could not retrieve history: {error}"
        )


# =====================================================
# ABOUT
# =====================================================

else:

    st.markdown("""
    <div class="hero">
        <h1>About SocialShield</h1>
        <p>
        An AI-based educational project for analyzing
        social media account characteristics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    st.write("""
    SocialShield is a machine-learning demonstration project.
    It analyzes public profile characteristics and estimates
    whether an account appears suspicious.
    """)

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "Pandas",
        "Scikit-learn",
        "Random Forest Classification",
        "Supabase PostgreSQL",
        "Feature Engineering"
    ]

    for technology in technologies:
        st.markdown(f"- {technology}")

    st.subheader("Working Process")

    st.markdown("""
    1. User creates an account or logs in.
    2. User enters public profile information.
    3. The application extracts machine-learning features.
    4. The Random Forest model generates an estimate.
    5. The result is saved in Supabase.
    6. The user can view or delete their own scan history.
    """)

    st.subheader("Disclaimer")

    st.info(
        "SocialShield is an educational demonstration. "
        "Predictions trained on synthetic data are not proof "
        "of account authenticity."
    )
