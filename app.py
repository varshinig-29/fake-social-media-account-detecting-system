"""Streamlit interface for account-level fake-profile screening."""

from __future__ import annotations

import html
import base64
import hashlib
import hmac
import json
import math
import re
import secrets as secure_random
import time
from pathlib import Path
from urllib.parse import urlencode

import joblib
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from connectors import PLATFORMS, SocialConnectors, parse_account_identifier
from generate_data import generate_dataset
from train_model import MODEL_FEATURES, engineer_features, train_and_save_model


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "fake_detector_pipeline.pkl"
DATA_PATH = APP_DIR / "data" / "social_accounts.csv"
APP_NAME = "Fake Social Media Account Detecting System"

st.set_page_config(page_title=APP_NAME, page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    :root { --cyan:#00F0FF; --violet:#8B5CF6; --emerald:#10B981; --amber:#F59E0B; --red:#EF4444; --muted:#94A3B8; }
    html, body, [data-testid="stAppViewContainer"] { background:#050811; color:#E8F2FF; }
    [data-testid="stAppViewContainer"] { background-image: radial-gradient(ellipse at 13% 0%, rgba(0,240,255,.10), transparent 31%), radial-gradient(ellipse at 83% 8%, rgba(139,92,246,.12), transparent 28%), linear-gradient(rgba(56,189,248,.035) 1px, transparent 1px), linear-gradient(90deg, rgba(56,189,248,.035) 1px, transparent 1px); background-size:auto,auto,36px 36px,36px 36px; }
    [data-testid="stHeader"] { background:rgba(5,8,17,.82); }
    [data-testid="stSidebar"] { background:rgba(7,12,25,.96); border-right:1px solid rgba(56,189,248,.18); }
    h1,h2,h3,h4,p,li,label { font-family:'Space Grotesk',sans-serif; }
    h1 { letter-spacing:-.04em; }
    [data-testid="stMetric"] { background:rgba(13,20,38,.72); border:1px solid rgba(56,189,248,.18); padding:14px 16px; border-radius:14px; box-shadow:0 8px 32px rgba(0,0,0,.28); }
    [data-testid="stMetricValue"] { font-family:'JetBrains Mono',monospace; color:#00F0FF; }
    [data-testid="stMetricLabel"] { color:#A9BBD0; }
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] { background:rgba(10,16,31,.9); border-color:rgba(56,189,248,.26); color:#E8F2FF; }
    .hero { padding:24px 26px; border:1px solid rgba(56,189,248,.24); border-radius:18px; background:linear-gradient(120deg,rgba(13,20,38,.91),rgba(15,17,39,.78)); box-shadow:0 10px 40px rgba(0,0,0,.35); margin:0 0 20px; }
    .hero-kicker { font:600 11px 'JetBrains Mono',monospace; color:#91A8C4; letter-spacing:.18em; text-transform:uppercase; }
    .hero-title { font:700 clamp(28px,4vw,44px) 'Space Grotesk',sans-serif; color:#F3F8FF; margin:8px 0 4px; }
    .hero-title span { color:#00F0FF; text-shadow:0 0 24px rgba(0,240,255,.33); }
    .hero-sub { color:#A4B5CC; font:400 14px 'Space Grotesk',sans-serif; }
    .online-pill { display:inline-flex; align-items:center; gap:9px; border:1px solid rgba(16,185,129,.45); border-radius:999px; color:#9AF2D4; background:rgba(16,185,129,.08); padding:8px 12px; font:600 10px 'JetBrains Mono',monospace; letter-spacing:.08em; }
    .online-dot { width:7px;height:7px;border-radius:50%;background:#10B981;box-shadow:0 0 12px #10B981;animation:pulse 1.5s infinite; }
    @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.4;transform:scale(.76)} }
    .glass { background:rgba(13,20,38,.72); backdrop-filter:blur(16px); border:1px solid rgba(56,189,248,.22); border-radius:16px; box-shadow:0 8px 32px rgba(0,0,0,.45); padding:18px 20px; }
    .verdict { border-radius:16px; padding:18px 20px; border:1px solid; margin:6px 0 14px; }
    .verdict-title { font:700 22px 'Space Grotesk',sans-serif; letter-spacing:.02em; }
    .verdict-note { margin-top:5px; color:#B8C6D8; font:13px 'Space Grotesk',sans-serif; }
    .verdict-fake { color:#FF8888; border-color:rgba(239,68,68,.55); background:linear-gradient(115deg,rgba(127,29,29,.30),rgba(13,20,38,.85)); box-shadow:0 0 28px rgba(239,68,68,.12); }
    .verdict-real { color:#70F0C5; border-color:rgba(16,185,129,.52); background:linear-gradient(115deg,rgba(6,78,59,.30),rgba(13,20,38,.85)); box-shadow:0 0 28px rgba(16,185,129,.12); }
    .verdict-review { color:#FFD37A; border-color:rgba(245,158,11,.52); background:linear-gradient(115deg,rgba(120,53,15,.27),rgba(13,20,38,.85)); box-shadow:0 0 28px rgba(245,158,11,.10); }
    .source-tag { display:inline-block; color:#9AEFFF; border:1px solid rgba(0,240,255,.30); background:rgba(0,240,255,.07); border-radius:999px; padding:5px 9px; margin:4px 0 10px; font:600 10px 'JetBrains Mono',monospace; letter-spacing:.06em; }
    .signal-wrap { margin:12px 0 15px; }
    .signal-head { display:flex;justify-content:space-between;gap:12px;color:#C5D3E4;font:500 12px 'JetBrains Mono',monospace;margin-bottom:6px; }
    .signal-track {height:7px;border-radius:8px;background:rgba(148,163,184,.14);overflow:hidden;border:1px solid rgba(148,163,184,.12);}
    .signal-fill {height:100%;border-radius:8px;background:linear-gradient(90deg,#8B5CF6,#00F0FF);box-shadow:0 0 12px rgba(0,240,255,.35);}
    .status-on {color:#6EE7B7;font:600 11px 'JetBrains Mono',monospace;}
    .status-off {color:#A9B4C2;font:500 11px 'JetBrains Mono',monospace;}
    .small-note {color:#93A4BA;font:12px 'Space Grotesk',sans-serif;}
    div.stButton > button { border-radius:10px; border:1px solid rgba(56,189,248,.30); background:rgba(11,19,36,.92); color:#CDEEFF; }
    div.stButton > button:hover { border-color:#00F0FF; color:#00F0FF; box-shadow:0 0 16px rgba(0,240,255,.14); }
    div.stButton > button[kind="primary"] { background:linear-gradient(90deg,rgba(8,145,178,.34),rgba(91,33,182,.32)); border:1px solid rgba(0,240,255,.48); }
    div[data-testid="stForm"] { border:1px solid rgba(56,189,248,.20); border-radius:14px; background:rgba(13,20,38,.46); padding:16px; }
    [data-testid="stTabs"] button { color:#9FB2CA; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:#00F0FF; }
    hr { border-color:rgba(56,189,248,.15); }
    </style>
    """,
    unsafe_allow_html=True,
)


def _secret_value(key: str):
    try:
        if key in st.secrets:
            value = st.secrets.get(key)
            if value not in (None, ""):
                return value
    except Exception:
        # No secrets.toml is a valid local-development setup.
        pass
    nested_map = {
        "META_ACCESS_TOKEN": ("meta", "access_token"),
        "IG_BUSINESS_ACCOUNT_ID": ("meta", "instagram_user_id"),
        "META_API_VERSION": ("meta", "api_version"),
        "INSTAGRAM_APP_ID": ("instagram", "app_id"),
        "INSTAGRAM_APP_SECRET": ("instagram", "app_secret"),
        "INSTAGRAM_CONFIG_ID": ("instagram", "config_id"),
        "INSTAGRAM_REDIRECT_URI": ("instagram", "redirect_uri"),
        "INSTAGRAM_API_VERSION": ("instagram", "api_version"),
        "YOUTUBE_API_KEY": ("youtube", "api_key"),
    }
    if key in nested_map:
        section, field = nested_map[key]
        try:
            return st.secrets.get(section, {}).get(field)
        except Exception:
            # Missing secrets.toml also raises while resolving nested keys.
            return None
    return None


def get_credentials() -> dict:
    names = [
        "META_ACCESS_TOKEN", "IG_BUSINESS_ACCOUNT_ID", "META_API_VERSION",
        "INSTAGRAM_APP_ID", "INSTAGRAM_APP_SECRET", "INSTAGRAM_CONFIG_ID",
        "INSTAGRAM_REDIRECT_URI", "INSTAGRAM_API_VERSION",
        "INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_USERNAME", "INSTAGRAM_ACCOUNT_ID", "INSTAGRAM_ACCOUNTS",
        "X_BEARER_TOKEN", "YOUTUBE_API_KEY", "REDDIT_ACCESS_TOKEN", "REDDIT_USER_AGENT",
    ]
    saved = st.session_state.get("connected_tokens", {})
    return {name: saved.get(name) or _secret_value(name) for name in names}


@st.cache_resource(show_spinner="Loading account screening model…")
def load_model_bundle(model_revision: str = "profile-text-v2"):
    if not DATA_PATH.exists():
        generate_dataset(save_path=str(DATA_PATH))
    if not MODEL_PATH.exists():
        train_and_save_model()
    return joblib.load(MODEL_PATH)


def _nonempty_count(profile: dict) -> int:
    count = 0
    for name in (
        "username", "username_digits_ratio", "display_name", "bio_text",
        "followers_count", "following_count", "posts_count", "account_age_days",
        "has_profile_pic", "bio_length", "has_external_url", "is_verified",
    ):
        value = profile.get(name)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        count += 1
    return count


def score_profile(profile: dict, bundle: dict) -> dict:
    profile = dict(profile)
    private_mode = profile.get("is_private") == 1
    if private_mode:
        # Private account timelines are never inspected. The classifier can
        # still use profile-header fields the provider exposes (name, handle,
        # bio, counts, age/count metadata, avatar, website, verification).
        profile["activity"] = {}
    row = pd.DataFrame([profile])
    engineered = engineer_features(row)
    pipeline = bundle["pipeline"]
    probabilities = pipeline.predict_proba(engineered)[0]
    classes = list(pipeline.classes_)
    fake_score = float(probabilities[classes.index(1)])
    confidence_fields = _nonempty_count(profile)
    age = profile.get("account_age_days")
    if confidence_fields < 4:
        verdict, key = "UNKNOWN / INSUFFICIENT DATA", "review"
        explanation = "Too few profile signals were available for a useful screening result."
    elif fake_score >= 0.50:
        verdict, key = "FAKE / BOT PATTERN", "fake"
        explanation = "The available profile signals resemble the synthetic fake-account examples. This is a review flag, not proof."
    else:
        verdict, key = "REAL PATTERN", "real"
        if age is not None and age <= 14:
            explanation = "The available signals fall on the real-pattern side, though this is a very new account and should be reviewed."
        else:
            explanation = "The available signals resemble the synthetic real-account examples. This is not an identity verification."

    reasons = []
    digit_ratio = profile.get("username_digits_ratio")
    if digit_ratio is not None and digit_ratio >= 0.25:
        reasons.append(f"Many username characters are digits ({digit_ratio:.0%}); this is one weak screening signal.")
    display_name = str(profile.get("display_name") or "")
    name_chars = [char for char in display_name if char.isalnum()]
    name_digit_ratio = sum(char.isdigit() for char in name_chars) / len(name_chars) if name_chars else 0
    if name_digit_ratio >= 0.25:
        reasons.append("The display name contains a high digit share; this can be normal for gamer, brand, or fan accounts too.")
    bio = str(profile.get("bio_text") or "").lower()
    spam_terms = re.findall(r"\b(?:airdrop|giveaway|claim|bonus|free|crypto|profit|signals|dm|whatsapp|telegram|investment)\b", bio)
    if spam_terms:
        reasons.append("The profile bio contains promotional terms that deserve a closer look: " + ", ".join(sorted(set(spam_terms))[:5]) + ".")
    followers, following = profile.get("followers_count"), profile.get("following_count")
    if followers is not None and following is not None and following > 0:
        ratio = followers / (following + 1)
        if ratio < 0.12:
            reasons.append("Following count is much higher than follower count; this can occur on real accounts too.")
    posts, age_days = profile.get("posts_count"), profile.get("account_age_days")
    if posts is not None and age_days is not None and age_days >= 0:
        rate = posts / (age_days + 1)
        if rate > 5:
            reasons.append(f"High profile-wide posting volume was observed ({rate:.1f} items/day by lifetime count).")
    if profile.get("has_profile_pic") == 0 and profile.get("bio_length") is not None and profile.get("bio_length") < 15:
        reasons.append("The profile has both a missing picture signal and a very short bio.")
    activity = profile.get("activity") or {}
    if not private_mode and activity.get("max_items_in_one_day") and activity["max_items_in_one_day"] >= 10:
        reasons.append("A burst of public posting activity was observed; automated and legitimate accounts can both post in bursts.")
    if private_mode:
        reasons.append("Private profile: the model used returned profile-header details only; private posts were not accessed.")
    if not reasons:
        reasons.append("No single available profile signal is decisive; treat the score as a screening aid only.")
    return {
        "fake_score": fake_score,
        "real_score": 1 - fake_score,
        "verdict": verdict,
        "key": key,
        "explanation": explanation,
        "reasons": reasons,
        "profile": profile,
        "coverage": confidence_fields,
        "coverage_total": len(MODEL_FEATURES),
    }


def _entropy_ratio(username: str) -> float:
    chars = [char.lower() for char in username if char.isalnum()]
    if len(chars) < 2:
        return 0.0
    counts = {char: chars.count(char) for char in set(chars)}
    entropy = -sum((n / len(chars)) * math.log2(n / len(chars)) for n in counts.values())
    return min(1.0, entropy / math.log2(max(2, min(36, len(chars)))))


def _signals(profile: dict, username: str) -> list[tuple[str, float | None, str]]:
    followers, following = profile.get("followers_count"), profile.get("following_count")
    if followers is None or following is None:
        ratio_anomaly = None
    else:
        ratio = float(followers) / (float(following) + 1)
        ratio_anomaly = 100 / (1 + math.exp(max(-30, min(30, 8 * (ratio - 0.18)))))
    posts, age = profile.get("posts_count"), profile.get("account_age_days")
    velocity = (float(posts) / (float(age) + 1)) if posts is not None and age is not None else None
    velocity_bar = min(100.0, velocity / 10 * 100) if velocity is not None else None
    entropy = _entropy_ratio(username) * 100
    name = str(profile.get("display_name") or "")
    name_chars = [char for char in name if char.isalnum()]
    name_digit_ratio = sum(char.isdigit() for char in name_chars) / len(name_chars) if name_chars else 0
    bio = str(profile.get("bio_text") or "").lower()
    promo_count = len(re.findall(r"\b(?:airdrop|giveaway|claim|bonus|free|crypto|profit|signals|dm|whatsapp|telegram|investment)\b", bio))
    name_bio_signal = min(100.0, name_digit_ratio * 60 + promo_count * 15)
    observed = [profile.get(key) is not None for key in (
        "username", "display_name", "bio_text", "followers_count", "following_count",
        "has_profile_pic", "has_external_url", "account_age_days", "posts_count",
    )]
    completeness = 100 * sum(observed) / len(observed) if any(observed) else None
    return [
        ("Follower / following ratio signal", ratio_anomaly, "cyan"),
        ("Public posting velocity" if profile.get("is_private") != 1 else "Private account · posting activity not used", velocity_bar if profile.get("is_private") != 1 else None, "violet"),
        ("Username character entropy", entropy, "cyan"),
        ("Bio and display-name indicators", name_bio_signal, "amber"),
        ("Profile field coverage", completeness, "green"),
    ]


def _render_signals(profile: dict, username: str):
    bars = []
    for label, value, _color in _signals(profile, username):
        if value is None:
            shown, width = "Unavailable", 0
        else:
            shown, width = f"{value:.0f}%", max(0, min(100, value))
        bars.append(
            '<div class="signal-wrap"><div class="signal-head"><span>'
            + html.escape(label)
            + f'</span><span>{shown}</span></div><div class="signal-track"><div class="signal-fill" style="width:{width:.1f}%"></div></div></div>'
        )
    st.markdown("".join(bars), unsafe_allow_html=True)


def render_activity(profile: dict):
    activity = profile.get("activity") or {}
    if "sampled_public_items" not in activity:
        if activity.get("note"):
            st.caption(activity["note"])
        return
    a, b, c = st.columns(3)
    a.metric("Public items sampled", activity.get("sampled_public_items", "—"))
    b.metric("Items in last 30 days", activity.get("items_last_30_days", "—"))
    gap = activity.get("median_gap_hours")
    c.metric("Median posting gap", f"{gap:g} hrs" if gap is not None else "Not enough samples")
    st.caption("Activity timing and aggregate counts only; post text, captions, and images are not used for the verdict.")


def render_result(result: dict, source: str, bundle: dict):
    profile = result["profile"]
    username = str(profile.get("username") or st.session_state.get("account_identifier", "account"))
    st.markdown(f'<span class="source-tag">{html.escape(source)}</span>', unsafe_allow_html=True)
    if profile.get("is_private") == 1:
        st.info("Private account mode: the score uses profile details the platform exposes, such as username, display name, bio, counts, and available header metadata. Private posts are not accessed.")
    else:
        render_activity(profile)

    left, right = st.columns([1.05, 1.0], gap="large")
    with left:
        style = {"fake": "verdict-fake", "real": "verdict-real", "review": "verdict-review"}[result["key"]]
        st.markdown(
            f'<div class="verdict {style}"><div class="verdict-title">{html.escape(result["verdict"])}</div>'
            f'<div class="verdict-note">{html.escape(result["explanation"])}</div></div>',
            unsafe_allow_html=True,
        )
        fake_percent = result["fake_score"] * 100
        real_percent = result["real_score"] * 100
        m1, m2 = st.columns(2)
        m1.metric("Fake-pattern score", f"{fake_percent:.1f}/100")
        m2.metric("Real-pattern score", f"{real_percent:.1f}/100")
        st.caption("These are uncalibrated model scores, not probabilities or proof. Both scores are complementary.")
        st.markdown("**Signals behind this screening result**")
        for reason in result["reasons"]:
            st.markdown(f"- {reason}")

    with right:
        color = {"fake": "#EF4444", "real": "#10B981", "review": "#F59E0B"}[result["key"]]
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fake_percent,
            number={"suffix": "/100", "font": {"family": "JetBrains Mono", "size": 28, "color": "#E8F2FF"}},
            title={"text": "FAKE PATTERN SCORE", "font": {"family": "Space Grotesk", "size": 14, "color": "#AFC2D8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#71839A", "tickfont": {"color": "#71839A"}},
                "bar": {"color": color, "thickness": .22},
                "bgcolor": "rgba(5,8,17,0)", "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "rgba(16,185,129,.17)"},
                    {"range": [35, 65], "color": "rgba(245,158,11,.15)"},
                    {"range": [65, 100], "color": "rgba(239,68,68,.18)"},
                ],
            },
        ))
        gauge.update_layout(height=275, margin={"l": 26, "r": 26, "t": 48, "b": 0}, paper_bgcolor="rgba(0,0,0,0)", font_color="#D8E7F7")
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
        _render_signals(profile, username)

    st.caption(f"Profile evidence coverage: {result['coverage']} of {result['coverage_total']} model inputs. Missing API fields are imputed and may reduce reliability.")


def _safe_number(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None
    except (TypeError, ValueError):
        return None


def manual_override_form(identifier: dict, partial_profile: dict, bundle: dict):
    st.subheader("Manual profile fallback")
    st.write("This platform did not provide enough data through its official API. Enter the profile-header details visible to you; leave anything unknown blank.")
    current_platform = identifier.get("platform", "Other")
    st.caption(f"Account: @{identifier.get('username', '')} · {current_platform}")
    private = st.checkbox(
        "This is a private account",
        value=bool(partial_profile.get("is_private") or 0),
        key="manual_private",
    )
    with st.form("manual_profile_form"):
        if private:
            st.caption("Private mode uses accessible profile-header fields only; private posts and timelines are not checked.")
        else:
            st.caption("Public mode uses profile-header fields and recent public activity when the official API allows it.")
        display_name = st.text_input("Profile display name", value=str(partial_profile.get("display_name") or ""), key="manual_display_name")
        bio_text = st.text_area("Profile bio", value=str(partial_profile.get("bio_text") or ""), key="manual_bio_text", height=80)
        col1, col2, col3 = st.columns(3)
        typed = {}
        numeric_fields = [
            ("followers_count", "Followers", col1),
            ("following_count", "Following", col2),
            ("posts_count", "Posts / videos count (if visible)", col3),
            ("account_age_days", "Account age in days (if known)", col1),
        ]
        for name, label, column in numeric_fields:
            previous = partial_profile.get(name)
            default = "" if previous is None else str(int(previous) if float(previous).is_integer() else previous)
            typed[name] = column.text_input(label, value=default, key=f"manual_{name}")
        d1, d2, d3 = st.columns(3)
        known_pic = partial_profile.get("has_profile_pic")
        has_pic = d1.checkbox("Profile picture", value=bool(known_pic) if known_pic is not None else False, key="manual_pic")
        has_url = d2.checkbox("External link", value=bool(partial_profile.get("has_external_url") or 0), key="manual_url")
        verified = d3.checkbox("Verified badge", value=bool(partial_profile.get("is_verified") or 0), key="manual_verified")
        submitted = st.form_submit_button("Score entered profile", type="primary", use_container_width=True)
    if submitted:
        profile = {key: value for key, value in partial_profile.items() if key != "activity"}
        profile.setdefault("platform", current_platform)
        profile["username"] = identifier.get("username", "")
        profile["username_digits_ratio"] = float(partial_profile.get("username_digits_ratio", 0))
        profile["display_name"] = display_name.strip() or None
        profile["bio_text"] = bio_text.strip() or None
        profile["bio_length"] = len(profile["bio_text"]) if profile["bio_text"] is not None else None
        for key, raw in typed.items():
            profile[key] = _safe_number(raw)
        profile["has_profile_pic"] = int(has_pic)
        profile["has_external_url"] = int(has_url)
        profile["is_verified"] = int(verified)
        profile["is_private"] = int(private)
        profile["activity"] = {}
        result = score_profile(profile, bundle)
        st.session_state["manual_result"] = (result, "PROFILE HEADER TELEMETRY")
        st.session_state.pop("lookup_pending", None)
        st.rerun()


def _credentials_panel(bundle):
    with st.sidebar:
        st.markdown("### Connected Social Apps & API Hub")
        saved = st.session_state.get("connected_tokens", {})
        with st.expander("Connect app tokens / API keys", expanded=False):
            st.caption("Credentials stay in this browser session. For deployment, use Streamlit secrets instead of sharing tokens.")
            with st.form("credential_form"):
                ig_app_id = st.text_input("Instagram App ID", key="input_ig_app_id", placeholder="From Meta App Dashboard")
                ig_app_secret = st.text_input("Instagram App Secret", type="password", key="input_ig_app_secret", placeholder="From Meta App Dashboard")
                ig_config_id = st.text_input("Instagram Login configuration ID", key="input_ig_config_id", placeholder="From Meta → Facebook Login for Business → Configurations")
                ig_redirect_uri = st.text_input("Instagram OAuth redirect URI", key="input_ig_redirect_uri", placeholder="HTTPS app URL, e.g. https://your-app.streamlit.app/")
                x_token = st.text_input("X API bearer token", type="password", key="input_x_token", placeholder="Optional")
                yt_key = st.text_input("YouTube Data API key", type="password", key="input_yt_key", placeholder="Optional")
                reddit_token = st.text_input("Reddit OAuth access token", type="password", key="input_reddit_token", placeholder="Optional")
                reddit_agent = st.text_input("Reddit User-Agent", key="input_reddit_agent", value="web:fake-social-account-detector:v1.0")
                save = st.form_submit_button("Save for this session", use_container_width=True)
            if save:
                updated = dict(saved)
                for key, value in {
                    "INSTAGRAM_APP_ID": ig_app_id,
                    "INSTAGRAM_APP_SECRET": ig_app_secret,
                    "INSTAGRAM_CONFIG_ID": ig_config_id,
                    "INSTAGRAM_REDIRECT_URI": ig_redirect_uri,
                    "X_BEARER_TOKEN": x_token,
                    "YOUTUBE_API_KEY": yt_key,
                    "REDDIT_ACCESS_TOKEN": reddit_token,
                    "REDDIT_USER_AGENT": reddit_agent,
                }.items():
                    if value.strip():
                        updated[key] = value.strip()
                st.session_state["connected_tokens"] = updated
                st.success("Connection settings saved for this session.")

        credentials = get_credentials()
        oauth_message = st.session_state.pop("instagram_oauth_message", None)
        if oauth_message:
            kind, message = oauth_message
            (st.success if kind == "success" else st.error)(message)
        st.markdown("#### Instagram Login")
        instagram_token = credentials.get("INSTAGRAM_ACCESS_TOKEN")
        instagram_accounts = credentials.get("INSTAGRAM_ACCOUNTS") or []
        if isinstance(instagram_accounts, str):
            try:
                instagram_accounts = json.loads(instagram_accounts)
            except json.JSONDecodeError:
                instagram_accounts = []
        instagram_username = credentials.get("INSTAGRAM_USERNAME")
        if instagram_token:
            connected_names = [
                str(account.get("username"))
                for account in instagram_accounts
                if isinstance(account, dict) and account.get("username")
            ]
            if not connected_names and instagram_username:
                connected_names = [str(instagram_username)]
            connected_label = ", ".join(f"@{name}" for name in connected_names) or "professional account"
            st.markdown(
                f'<div class="status-on">● Instagram · Connected as {html.escape(connected_label)}</div>',
                unsafe_allow_html=True,
            )
            if st.button("Disconnect Instagram", key="disconnect_instagram"):
                saved = dict(st.session_state.get("connected_tokens", {}))
                saved.pop("INSTAGRAM_ACCESS_TOKEN", None)
                saved.pop("INSTAGRAM_USERNAME", None)
                saved.pop("INSTAGRAM_ACCOUNT_ID", None)
                saved.pop("INSTAGRAM_ACCOUNTS", None)
                st.session_state["connected_tokens"] = saved
                st.rerun()
        else:
            app_id = credentials.get("INSTAGRAM_APP_ID")
            app_secret = credentials.get("INSTAGRAM_APP_SECRET")
            config_id = credentials.get("INSTAGRAM_CONFIG_ID")
            redirect_uri = credentials.get("INSTAGRAM_REDIRECT_URI")
            if app_id and app_secret and config_id and redirect_uri:
                state = _make_instagram_state(app_secret, app_id, config_id, redirect_uri)
                auth_url = "https://www.facebook.com/dialog/oauth?" + urlencode({
                    "client_id": app_id,
                    "config_id": config_id,
                    "redirect_uri": redirect_uri,
                    "response_type": "code",
                    "state": state,
                    "display": "popup",
                    "prompt": "login",
                })
                st.link_button("Connect Instagram account", auth_url, type="primary", use_container_width=True)
                st.caption("Connect a professional Instagram account and share it with this app. Only profile metadata is used by the checker.")
            else:
                st.info("Add the Meta App ID, App Secret, configuration ID, and registered HTTPS redirect URI above to enable Instagram connection.")
        if credentials.get("META_ACCESS_TOKEN"):
            st.caption("Meta access token is used for Facebook Pages only. Instagram uses its separate Unified Login connection.")

        statuses = [
            ("Instagram Profile API", bool(credentials.get("INSTAGRAM_ACCESS_TOKEN"))),
            ("Facebook Pages · Meta", bool(credentials.get("META_ACCESS_TOKEN"))),
            ("X API v2", bool(credentials.get("X_BEARER_TOKEN"))),
            ("YouTube Data API", bool(credentials.get("YOUTUBE_API_KEY"))),
            ("Reddit OAuth API", bool(credentials.get("REDDIT_ACCESS_TOKEN"))),
            ("TikTok / LinkedIn", False),
        ]
        for label, connected in statuses:
            if connected:
                st.markdown(f'<div class="status-on">● {html.escape(label)} · Connected</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="status-off">○ {html.escape(label)} · Standby / limited</div>', unsafe_allow_html=True)
        with st.expander("OAuth and API access notes"):
            st.markdown("""
            - **Instagram:** A connected professional account can be checked directly. The app also attempts Meta Business Discovery for other public Business/Creator usernames using profile fields only. Business Discovery requires Meta's Facebook Login for Business API path and the permissions Meta requires for your app; the current `instagram_basic`-only configuration may need a separate approved setup. It cannot look up arbitrary numeric IDs or personal/private accounts. Posts and media are not fetched.
            - **Facebook:** the connector supports Pages, not personal profiles.
            - **X / YouTube:** API credentials, quotas, and scopes must be enabled for your developer project.
            - **Reddit:** this app uses OAuth and a descriptive User-Agent.
            - **TikTok / LinkedIn:** official profile APIs do not allow arbitrary public-account lookups from this app.

            The Meta App ID, App Secret, configuration ID, and HTTPS redirect URI must match the Meta App Dashboard. OAuth tokens stay in the current browser session and are cleared when disconnected. Business Discovery errors return UNKNOWN with an API access explanation; the app does not scrape Instagram pages as a fallback.
            """)

        st.divider()
        st.markdown("#### Synthetic model validation")
        c1, c2 = st.columns(2)
        c1.metric("Holdout accuracy", f"{bundle.get('accuracy', 0):.1%}")
        c2.metric("Holdout ROC-AUC", f"{bundle.get('roc_auc', 0):.3f}")
        st.caption("Measured on generated classroom data only; not real-account accuracy.")
        if st.button("Retrain ML model now", use_container_width=True):
            with st.spinner("Generating and training the screening model…"):
                if not DATA_PATH.exists():
                    generate_dataset(save_path=str(DATA_PATH))
                train_and_save_model()
                load_model_bundle.clear()
            st.success("Model retrained on the synthetic dataset.")
            st.rerun()


def main():
    _handle_instagram_oauth_callback()
    if st.session_state.get("ui_revision") != "account-text-no-presets-v2":
        for key in ("account_identifier", "manual_result", "last_scan", "lookup_pending", "demo_profile_pending", "run_demo_now"):
            st.session_state.pop(key, None)
        st.session_state["platform_hint"] = "Auto-detect"
        st.session_state["ui_revision"] = "account-text-no-presets-v2"
    bundle = load_model_bundle("profile-text-v2")
    _credentials_panel(bundle)

    st.markdown(
        '<div class="hero"><div class="hero-kicker">ACCOUNT-LEVEL CYBER FORENSICS</div>'
        '<div class="hero-title">Fake Social Media <span>Account Detecting System</span></div>'
        '<div class="hero-sub">Screen account profile signals. Instagram checks use shared profile fields only; posts, captions, and images are not fetched or analyzed. Results are review aids, not proof.</div>'
        '<div style="margin-top:15px"><span class="online-pill"><span class="online-dot"></span>SYSTEM ONLINE // ML ENGINE ACTIVE</span></div></div>',
        unsafe_allow_html=True,
    )

    check_tab, batch_tab, about_tab = st.tabs(["Check an account", "Batch CSV scanner", "How it works"])
    with check_tab:
        st.markdown("#### Account lookup")
        st.caption("Enter a profile URL, username, or account ID. Instagram checks use the connected account or Meta Business Discovery for eligible public Business/Creator usernames. Other numeric IDs and personal/private accounts may be unavailable through Meta's official API.")

        with st.form("account_lookup_form"):
            c1, c2 = st.columns([3, 1])
            target = c1.text_input("Paste Profile URL, @Username, or Account ID", key="account_identifier", placeholder="https://www.instagram.com/username")
            platform_hint = c2.selectbox("Platform", ["Auto-detect"] + PLATFORMS, key="platform_hint")
            submitted = st.form_submit_button("🔍 Connect & Check Account", type="primary", use_container_width=True)

        request_check = submitted

        if request_check:
            st.session_state.pop("manual_result", None)
            st.session_state.pop("last_scan", None)
            for key in (
                "manual_private", "manual_followers_count", "manual_following_count",
                "manual_posts_count", "manual_account_age_days", "manual_bio_length",
                "manual_pic", "manual_url", "manual_verified", "manual_display_name", "manual_bio_text",
            ):
                st.session_state.pop(key, None)
            try:
                identifier = parse_account_identifier(target, platform_hint)
                with st.spinner(f"Looking up {identifier['platform']} account through its official API…"):
                    fetched = SocialConnectors(get_credentials()).lookup(identifier)
                if fetched.get("ok"):
                    profile = fetched["profile"]
                    profile["username"] = fetched.get("username")
                    scored = score_profile(profile, bundle)
                    st.session_state["last_scan"] = (scored, "LIVE API FETCHED")
                    st.session_state.pop("lookup_pending", None)
                else:
                    partial = {
                        "platform": identifier["platform"],
                        "username": identifier["username"],
                        "username_digits_ratio": sum(ch.isdigit() for ch in identifier["username"]) / max(1, sum(ch.isalnum() for ch in identifier["username"])),
                        "display_name": "",
                        "bio_text": "",
                        "activity": {},
                    }
                    st.session_state["lookup_pending"] = (identifier, partial, fetched.get("error", "Live lookup is unavailable."))
            except ValueError as exc:
                st.error(str(exc))

        if st.session_state.get("lookup_pending"):
            identifier, partial, error = st.session_state["lookup_pending"]
            st.warning(error)
            st.info("Current status: UNKNOWN / LIVE DATA UNAVAILABLE. If you can see this profile, enter its visible header details below to get a screening score.")
            manual_override_form(identifier, partial, bundle)

        if st.session_state.get("manual_result"):
            result, source = st.session_state.pop("manual_result")
            st.markdown("---")
            render_result(result, source, bundle)
        elif st.session_state.get("last_scan"):
            result, source = st.session_state["last_scan"]
            st.markdown("---")
            render_result(result, source, bundle)

    with batch_tab:
        st.markdown("#### Score a CSV of account profiles")
        st.caption("This scans account profile metadata only. Bio text is profile information; post text and images are not read.")
        st.download_button(
            "Download CSV template",
            data="platform,username,display_name,bio_text,username_digits_ratio,followers_count,following_count,posts_count,account_age_days,has_profile_pic,bio_length,has_external_url,is_verified,is_private\nInstagram,alex.photo,Alex Morgan,Photography and travel.,0.05,500,240,30,365,1,24,0,0,0\n",
            file_name="account_profiles_template.csv", mime="text/csv",
        )
        uploaded = st.file_uploader("Upload account profile CSV", type=["csv"], key="batch_file")
        if uploaded is not None:
            try:
                batch = pd.read_csv(uploaded)
                if batch.empty:
                    st.error("The uploaded CSV has no account rows.")
                else:
                    raw_names = batch["username"].astype(str) if "username" in batch else pd.Series([f"row-{i+1}" for i in range(len(batch))])
                    clean_batch = engineer_features(batch)
                    pipeline = bundle["pipeline"]
                    probs = pipeline.predict_proba(clean_batch)
                    classes = list(pipeline.classes_)
                    scores = probs[:, classes.index(1)]
                    coverage = batch.apply(lambda row: _nonempty_count(row.to_dict()), axis=1)
                    verdicts = []
                    for score, row_coverage, (_, row) in zip(scores, coverage, batch.iterrows()):
                        if row_coverage < 4:
                            verdicts.append("UNKNOWN / INSUFFICIENT DATA")
                        elif score >= .50:
                            verdicts.append("FAKE / BOT PATTERN")
                        else:
                            verdicts.append("REAL PATTERN")
                    output = batch.copy()
                    output["fake_pattern_score"] = (scores * 100).round(1)
                    output["real_pattern_score"] = ((1 - scores) * 100).round(1)
                    output["verdict"] = verdicts
                    output["input_row"] = raw_names.values
                    st.dataframe(output[["input_row", "platform", "fake_pattern_score", "real_pattern_score", "verdict"]], use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download scored accounts",
                        data=output.to_csv(index=False).encode("utf-8"),
                        file_name="account_screening_results.csv", mime="text/csv",
                    )
                    st.caption("Scores are uncalibrated and evaluated only against synthetic training data. Do not treat them as proof.")
            except Exception as exc:
                st.error(f"Could not read or score this CSV: {exc}")

    with about_tab:
        st.markdown("#### What the system checks")
        st.markdown("""
        1. **Read the target.** A profile URL or handle is parsed to identify the platform and account name.
        2. **Request allowed profile metadata.** Official API connectors retrieve fields available to the configured token and supported account type, including handle, display name, bio, counts, and other returned header details.
        3. **Use available account signals.** Instagram uses profile metadata only. Other supported APIs may provide limited aggregate activity counts; post text, captions, and images do not enter the classifier.
        4. **Prepare account features.** The app analyzes username/display-name patterns and bio wording, and derives follower/following ratio, lifetime posts per day, and an engagement proxy. Unavailable values stay missing.
        5. **Score and explain.** A Random Forest compares the supplied features to three synthetic classroom patterns: established real, new legitimate, and fake/bot.
        6. **Return a screening verdict.** With at least four usable profile signals, the app labels the result FAKE at a model score of 50% or above and REAL below 50%. UNKNOWN is reserved for API failure or too little profile data. A REAL result is a model-pattern match, not proof of identity or authenticity.

        **Important limitation:** The included labels are synthetic examples, not verified social-media accounts. Validation metrics measure performance on generated data only and do not establish accuracy on live accounts. Profile text and counts can be incomplete, ambiguous, or changed by account owners, so the result is a screening aid rather than proof.
        """)
        st.markdown("#### API coverage")
        st.markdown("Live account lookup is implemented for Instagram professional accounts explicitly shared with this app, Facebook Pages, X, YouTube, and Reddit when valid API credentials and permissions are configured. The Instagram connector cannot search an arbitrary profile ID or handle; the account must authorize and share access. Arbitrary TikTok and LinkedIn profiles, private personal Instagram profiles, and Facebook personal profiles are not available through these official connectors. If live lookup is unavailable, a user can score profile-header details visible to them. The web cannot bypass platform privacy controls.")
        st.markdown("The Instagram connector does not request posts or media. It uses fields such as username, name, bio, profile-picture presence, follower/following counts, and media count when Meta returns them for a shared professional account. Post text, captions, and images are never analyzed.")
        st.markdown("#### Run locally / deploy")
        st.code("python -m venv .venv\n.venv\\Scripts\\activate  # Windows\npython -m pip install -r requirements.txt\npython generate_data.py\npython train_model.py\nstreamlit run app.py", language="powershell")
        st.markdown("For Streamlit Community Cloud, push this project folder to GitHub, select `app.py` as the entrypoint, and add API credentials in the app's **Secrets** settings using `.streamlit/secrets.toml.example` as a guide.")


def _handle_instagram_oauth_callback():
    """Complete Meta Unified Login and keep the authorized token in session state."""
    try:
        params = st.query_params
        code = params.get("code")
        error = params.get("error_description") or params.get("error")
        if not code and not error:
            return

        if error:
            st.session_state["instagram_oauth_message"] = ("error", "Instagram connection was cancelled or denied. You can try again.")
            st.query_params.clear()
            return

        received_state = params.get("state")
        credentials = get_credentials()
        app_secret = credentials.get("INSTAGRAM_APP_SECRET")
        state_payload = _read_instagram_state(received_state, app_secret) if received_state and app_secret else None
        if not state_payload:
            st.session_state["instagram_oauth_message"] = ("error", "Meta sign-in could not be verified. Start the connection again from the API Hub.")
            st.query_params.clear()
            return

        app_id = credentials.get("INSTAGRAM_APP_ID") or state_payload.get("app_id")
        redirect_uri = credentials.get("INSTAGRAM_REDIRECT_URI") or state_payload.get("redirect_uri")
        config_id = credentials.get("INSTAGRAM_CONFIG_ID") or state_payload.get("config_id")
        if not (app_id and app_secret and config_id and redirect_uri):
            st.session_state["instagram_oauth_message"] = ("error", "Meta app configuration is missing. Add the App ID, App Secret, configuration ID, and HTTPS redirect URI again.")
            st.query_params.clear()
            return

        response = requests.get(
            f"https://graph.facebook.com/{credentials.get('INSTAGRAM_API_VERSION') or 'v27.0'}/oauth/access_token",
            params={
                "client_id": app_id,
                "client_secret": app_secret,
                "code": str(code),
            },
            timeout=20,
        )
        response.raise_for_status()
        token_payload = response.json()
        token = token_payload.get("access_token")
        if not token:
            raise ValueError("Meta did not return an access token.")

        version = credentials.get("INSTAGRAM_API_VERSION") or "v27.0"
        accounts_response = requests.get(
            f"https://graph.facebook.com/{version}/me/assigned_instagram_accounts",
            params={"fields": "id,username", "access_token": token},
            timeout=20,
        )
        accounts_response.raise_for_status()
        accounts_payload = accounts_response.json()
        accounts = accounts_payload.get("data") or []
        accounts = [
            {"id": str(account["id"]), "username": str(account["username"])}
            for account in accounts
            if isinstance(account, dict) and account.get("id") and account.get("username")
        ]
        if not accounts:
            raise ValueError("Meta login succeeded, but no Instagram professional account was shared with this app.")

        connected = dict(st.session_state.get("connected_tokens", {}))
        connected["INSTAGRAM_ACCESS_TOKEN"] = token
        connected["INSTAGRAM_ACCOUNTS"] = accounts
        connected["INSTAGRAM_ACCOUNT_ID"] = accounts[0]["id"]
        connected["INSTAGRAM_USERNAME"] = accounts[0]["username"]
        st.session_state["connected_tokens"] = connected
        if len(accounts) == 1:
            account_summary = f"@{accounts[0]['username']}"
        else:
            account_summary = f"{len(accounts)} Instagram accounts"
        st.session_state["instagram_oauth_message"] = ("success", f"Instagram connected: {account_summary}.")
    except (requests.RequestException, ValueError, TypeError):
        st.session_state["instagram_oauth_message"] = ("error", "Meta sign-in could not be completed. Check the app settings, configuration, and HTTPS redirect URI, then try again.")
    finally:
        # Remove the one-time authorization code from the browser address bar.
        try:
            st.query_params.clear()
        except Exception:
            pass


def _make_instagram_state(app_secret: str, app_id: str, config_id: str, redirect_uri: str) -> str:
    """Sign short-lived OAuth state so the callback can survive a fresh Streamlit session."""
    payload = json.dumps({
        "issued_at": int(time.time()),
        "nonce": secure_random.token_urlsafe(20),
        "app_id": str(app_id),
        "config_id": str(config_id),
        "redirect_uri": str(redirect_uri),
    }, separators=(",", ":")).encode("utf-8")
    encoded = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    signature = hmac.new(str(app_secret).encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{encoded}.{signature}"


def _read_instagram_state(state: str, app_secret: str) -> dict | None:
    """Validate the signed state and its ten-minute lifetime."""
    try:
        encoded, signature = str(state).rsplit(".", 1)
        expected = hmac.new(str(app_secret).encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None
        payload_raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        payload = json.loads(payload_raw.decode("utf-8"))
        issued_at = int(payload.get("issued_at", 0))
        if issued_at > int(time.time()) or int(time.time()) - issued_at > 600:
            return None
        if not payload.get("nonce") or not payload.get("app_id") or not payload.get("config_id") or not payload.get("redirect_uri"):
            return None
        return payload
    except (ValueError, TypeError, UnicodeError, json.JSONDecodeError):
        return None


if __name__ == "__main__":
    main()
