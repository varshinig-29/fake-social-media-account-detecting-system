
from pathlib import Path
import pandas as pd
import streamlit as st

from train_model import train_and_save_model
from features import build_features, MODEL_FEATURES


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fake_detector_pipeline.pkl"

HISTORY_PATH = BASE_DIR / "data" / "detection_history.csv"


# --------------------------------------------------
# STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SocialShield | Account Checker",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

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

    background: linear-gradient(
        120deg,
        rgba(18,50,66,.92),
        rgba(30,34,67,.88)
    );

    margin-bottom: 22px;
}

.hero p {
    color: #b7c8dc;
    font-size: 1rem;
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
    font-size: 1.5rem;
    font-weight: 700;
}

div.stButton > button {
    border-radius: 12px;
    border: 0;

    background: linear-gradient(
        90deg,
        #21b6a8,
        #5478e8
    );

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


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def get_model():

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        # Train a fresh model when the application starts.
        # This avoids using an incompatible old pickle file.
        model = train_and_save_model(MODEL_PATH)

        if not callable(getattr(model, "predict", None)):
            raise TypeError(
                "The trained model does not support predict()."
            )

        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError(
                "The trained model does not support predict_proba()."
            )

        if not hasattr(model, "classes_"):
            raise TypeError(
                "The trained model does not contain classes_."
            )

        return model

    except Exception as error:

        st.error(
            f"Model loading or training failed: {error}"
        )

        st.stop()


model = get_model()


# --------------------------------------------------
# SAVE ANALYSIS HISTORY
# --------------------------------------------------

def save_history(row):

    try:

        HISTORY_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        frame = pd.DataFrame([row])

        if HISTORY_PATH.exists():

            frame.to_csv(
                HISTORY_PATH,
                mode="a",
                header=False,
                index=False
            )

        else:

            frame.to_csv(
                HISTORY_PATH,
                index=False
            )

    except Exception as error:

        st.warning(
            f"Could not save history: {error}"
        )


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🛡️ SocialShield")

st.sidebar.caption(
    "AI-Based Fake Social Media Account Detection"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Account checker",
        "History",
        "About"
    ]
)


# ==================================================
# PAGE 1: ACCOUNT CHECKER
# ==================================================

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

    left, right = st.columns(
        [1.35, .85],
        gap="large"
    )

    # ----------------------------------------------
    # INPUT FORM
    # ----------------------------------------------

    with left:

        st.subheader(
            "Enter Account Information"
        )

        with st.form("profile_form"):

            username = st.text_input(
                "Username",
                placeholder="example_user"
            )

            platform = st.selectbox(
                "Select Platform",
                [
                    "Instagram",
                    "X",
                    "Facebook",
                    "YouTube",
                    "Other"
                ]
            )

            c1, c2 = st.columns(2)

            with c1:

                followers = st.number_input(
                    "Followers",
                    min_value=0,
                    max_value=1000000000,
                    value=250,
                    step=10
                )

                posts = st.number_input(
                    "Posts / uploads",
                    min_value=0,
                    max_value=100000000,
                    value=35
                )

                account_age_days = st.number_input(
                    "Account age (days)",
                    min_value=0,
                    max_value=50000,
                    value=400
                )

            with c2:

                following = st.number_input(
                    "Following",
                    min_value=0,
                    max_value=1000000000,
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

    # ----------------------------------------------
    # INFORMATION PANEL
    # ----------------------------------------------

    with right:

        st.subheader(
            "What is checked?"
        )

        st.info(
            "👤 Profile completeness"
        )

        st.info(
            "📊 Account activity"
        )

        st.info(
            "👥 Follower and following patterns"
        )

        st.info(
            "📅 Account age"
        )

        st.info(
            "🔎 Username characteristics"
        )

        st.warning(
            "Enter only public, non-sensitive information. "
            "Never enter passwords or private messages."
        )

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    if submitted:

        if not username.strip():

            st.error(
                "Please enter a username before analyzing."
            )

        else:

            try:

                # Collect input details
                raw = {

                    "username": username.strip(),

                    "followers": int(followers),

                    "following": int(following),

                    "posts": int(posts),

                    "account_age_days": int(
                        account_age_days
                    ),

                    "bio": bio.strip(),

                    "has_profile_pic": int(
                        has_profile_pic == "Yes"
                    ),

                    "is_verified": int(
                        is_verified == "Yes"
                    )
                }

                # Convert inputs into ML features
                features = build_features(raw)

                # Verify feature availability
                missing_features = [
                    feature
                    for feature in MODEL_FEATURES
                    if feature not in features
                ]

                if missing_features:

                    raise ValueError(
                        f"Missing features: {missing_features}"
                    )

                # Create prediction dataframe
                X = pd.DataFrame(
                    [
                        [
                            features[name]
                            for name in MODEL_FEATURES
                        ]
                    ],
                    columns=MODEL_FEATURES
                )

                # Convert all feature values to numeric
                X = X.apply(
                    pd.to_numeric,
                    errors="raise"
                )

                # Check model methods
                if not callable(
                    getattr(model, "predict", None)
                ):

                    raise TypeError(
                        "Model does not support prediction."
                    )

                # Predict result
                prediction = int(
                    model.predict(X)[0]
                )

                # Get prediction probabilities
                probabilities = model.predict_proba(X)[0]

                class_index = list(
                    model.classes_
                ).index(prediction)

                confidence = float(
                    probabilities[class_index]
                ) * 100

                # Convert prediction into readable result
                label = (
                    "Potentially suspicious"
                    if prediction == 1
                    else "Likely genuine"
                )

                # ----------------------------------
                # DISPLAY RESULT
                # ----------------------------------

                st.divider()

                st.subheader(
                    "Analysis Result"
                )

                a, b, c = st.columns(3)

                with a:

                    st.markdown(
                        f"""
                        <div class="metric-card">

                            <div class="metric-label">
                                Estimated Result
                            </div>

                            <div class="metric-value">
                                {label}
                            </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with b:

                    st.markdown(
                        f"""
                        <div class="metric-card">

                            <div class="metric-label">
                                Model Confidence
                            </div>

                            <div class="metric-value">
                                {confidence:.1f}%
                            </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with c:

                    st.markdown(
                        f"""
                        <div class="metric-card">

                            <div class="metric-label">
                                Platform
                            </div>

                            <div class="metric-value">
                                {platform}
                            </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                # ----------------------------------
                # FEATURE SUMMARY
                # ----------------------------------

                st.write(
                    "### Feature Summary"
                )

                feature_df = pd.DataFrame(
                    [features]
                )

                st.dataframe(
                    feature_df,
                    use_container_width=True,
                    hide_index=True
                )

                # ----------------------------------
                # CONFIDENCE BAR
                # ----------------------------------

                st.write(
                    "### Prediction Confidence"
                )

                st.progress(
                    min(
                        max(confidence / 100, 0.0),
                        1.0
                    )
                )

                # ----------------------------------
                # EXPLANATION
                # ----------------------------------

                st.warning(
                    "This is an educational estimate using "
                    "synthetic training data. It cannot prove "
                    "that an account is fake or genuine."
                )

                # ----------------------------------
                # SAVE HISTORY
                # ----------------------------------

                save_history({

                    "username": username.strip(),

                    "platform": platform,

                    "result": label,

                    "confidence": round(
                        confidence,
                        2
                    ),

                    "followers": int(followers),

                    "following": int(following),

                    "posts": int(posts),

                    "account_age_days": int(
                        account_age_days
                    )
                })

            except Exception as error:

                st.error(
                    "An error occurred during prediction."
                )

                st.exception(error)


# ==================================================
# PAGE 2: HISTORY
# ==================================================

elif page == "History":

    st.markdown("""
    <div class="hero">

        <h1>Analysis History</h1>

        <p>
        View previously analyzed social media accounts.
        </p>

    </div>
    """, unsafe_allow_html=True)

    if HISTORY_PATH.exists():

        try:

            history = pd.read_csv(
                HISTORY_PATH
            )

            if not history.empty:

                st.dataframe(
                    history.tail(100).iloc[::-1],
                    use_container_width=True,
                    hide_index=True
                )

                if st.button(
                    "🗑️ Clear History"
                ):

                    HISTORY_PATH.unlink(
                        missing_ok=True
                    )

                    st.success(
                        "Analysis history cleared."
                    )

                    st.rerun()

            else:

                st.info(
                    "No analysis history available."
                )

        except Exception as error:

            st.error(
                f"Could not read history: {error}"
            )

    else:

        st.info(
            "No accounts have been analyzed yet."
        )


# ==================================================
# PAGE 3: ABOUT
# ==================================================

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

    st.subheader(
        "Project Overview"
    )

    st.write("""
    SocialShield is a machine-learning demonstration
    project designed to analyze social media profile
    characteristics.

    It uses manually entered public profile information
    to estimate whether an account appears suspicious.
    """)

    st.subheader(
        "Technologies Used"
    )

    technologies = [
        "Python",
        "Streamlit",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Random Forest Classification",
        "Feature Engineering"
    ]

    for technology in technologies:

        st.markdown(
            f"- {technology}"
        )

    st.subheader(
        "Working Process"
    )

    st.markdown("""
    1. User enters public profile information.
    2. The system extracts numerical features.
    3. The Random Forest model analyzes the features.
    4. The application displays an estimated result.
    5. The analysis is saved in history.
    """)

    st.subheader(
        "Disclaimer"
    )

    st.info(
        "This project uses synthetic demonstration data. "
        "Its predictions are not validated real-world findings "
        "and should not be used as proof that an account is fake."
    )
