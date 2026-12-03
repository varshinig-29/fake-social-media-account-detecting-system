
from pathlib import Path
import pandas as pd
import streamlit as st

from train_model import load_or_train_model, MODEL_FEATURES
from features import build_features

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "fake_detector_pipeline.pkl"
HISTORY_PATH = BASE_DIR / "data" / "detection_history.csv"

st.set_page_config(
    page_title="SocialShield | Account Checker",
    page_icon="🛡️",
    layout="wide"
)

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
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif;
    color: #f5f9ff;
}

.hero {
    padding: 28px 30px;
    border: 1px solid #29465b;
    border-radius: 22px;
    background: linear-gradient(
        120deg,
        rgba(18,50,66,.92),
        rgba(30,34,67,.88)
    );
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
}

.metric-label {
    color: #9db2c9;
    font-size: .82rem;
}

.metric-value {
    color: #f4f8ff;
    font-size: 1.5rem;
    font-weight: 700;
}

div.stButton > button {
    border-radius: 12px;
    background: linear-gradient(90deg,#21b6a8,#5478e8);
    color: white;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_or_train_model(MODEL_PATH)


model = get_model()


def save_history(row):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame([row])

    if HISTORY_PATH.exists():
        frame.to_csv(
            HISTORY_PATH,
            mode="a",
            header=False,
            index=False
        )
    else:
        frame.to_csv(HISTORY_PATH, index=False)


st.sidebar.title("🛡️ SocialShield")

page = st.sidebar.radio(
    "Navigation",
    ["Account checker", "History", "About"]
)

if page == "Account checker":

    st.markdown("""
    <div class="hero">
        <h1>Social Media Account Analyzer</h1>
        <p>
        Analyze social media profile characteristics
        and estimate whether an account looks suspicious.
        </p>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.35, .85])

    with left:

        st.subheader("Enter Account Information")

        with st.form("profile_form"):

            username = st.text_input(
                "Username",
                placeholder="example_user"
            )

            platform = st.selectbox(
                "Platform",
                ["Instagram", "X", "Facebook", "YouTube", "Other"]
            )

            c1, c2 = st.columns(2)

            with c1:

                followers = st.number_input(
                    "Followers",
                    min_value=0,
                    value=250
                )

                posts = st.number_input(
                    "Posts / uploads",
                    min_value=0,
                    value=35
                )

                account_age_days = st.number_input(
                    "Account age (days)",
                    min_value=0,
                    value=400
                )

            with c2:

                following = st.number_input(
                    "Following",
                    min_value=0,
                    value=300
                )

                bio = st.text_area(
                    "Bio / description",
                    max_chars=500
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
                "Analyze Account",
                use_container_width=True
            )

    with right:

        st.subheader("What is checked?")

        st.info("Profile completeness")
        st.info("Account activity")
        st.info("Follower and following patterns")
        st.info("Account age")
        st.info("Username characteristics")

        st.warning(
            "Enter only public, non-sensitive information. "
            "Never enter account passwords."
        )

    if submitted:

        if not username.strip():

            st.error("Please enter a username.")

        else:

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

            X = pd.DataFrame(
                [[features[name] for name in MODEL_FEATURES]],
                columns=MODEL_FEATURES
            )

            prediction = int(model.predict(X)[0])

            probabilities = model.predict_proba(X)[0]

            class_index = list(model.classes_).index(
                prediction
            )

            confidence = float(
                probabilities[class_index]
            ) * 100

            label = (
                "Potentially suspicious"
                if prediction == 1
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
                use_container_width=True
            )

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.warning(
                "This is an educational estimate using synthetic "
                "training data. It cannot prove that an account is fake "
                "or genuine."
            )

            save_history({
                "username": username.strip(),
                "platform": platform,
                "result": label,
                "confidence": round(confidence, 2),
                "followers": int(followers),
                "following": int(following),
                "posts": int(posts),
                "account_age_days": int(account_age_days)
            })


elif page == "History":

    st.title("Analysis History")

    if HISTORY_PATH.exists():

        history = pd.read_csv(HISTORY_PATH)

        st.dataframe(
            history.tail(100).iloc[::-1],
            use_container_width=True
        )

        if st.button("Clear History"):

            HISTORY_PATH.unlink(missing_ok=True)

            st.success("History cleared.")

    else:

        st.info("No analysis history available.")


else:

    st.title("About SocialShield")

    st.write("""
    SocialShield is a machine-learning demonstration
    project for analyzing social media profile characteristics.

    The system uses:

    1. Python
    2. Streamlit
    3. Pandas
    4. Scikit-learn
    5. Random Forest Classification
    6. Feature Engineering

    The model uses synthetic demonstration data.
    Its predictions are not validated real-world findings.
    """)
