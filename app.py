"""Streamlit interface for account-level fake-profile screening."""

from __future__ import annotations

import html
import math
import os
import re
import secrets as py_secrets
import time
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from connectors import PLATFORMS, SocialConnectors, parse_account_identifier
from generate_data import generate_dataset
from instagram_oauth import InstagramOAuthError, authorization_url, complete_login, verify_state
from meta_business_oauth import MetaOAuthError, authorization_url as meta_authorization_url, complete_login as complete_meta_login, verify_state as verify_meta_state
from train_model import MODEL_FEATURES, engineer_features, train_and_save_model


APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env", override=False)
MODEL_PATH = APP_DIR / "models" / "fake_detector_pipeline.pkl"
DATA_PATH = APP_DIR / "data" / "social_accounts.csv"
APP_NAME = "Fake Social Media Account Detecting System"
APP_PUBLIC_URL = "https://fake-social-media-account-detecting-system.streamlit.app/"
# This app's Facebook Page ID, used only as a direct lookup fallback when
# Meta's /me/accounts endpoint omits a Page the user approved during login.
DEFAULT_META_PAGE_ID = "1480081935185042"
INSTAGRAM_SEARCH_SOURCE_USERNAME = "__hari__charan__10"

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
    .ig-profile-card { background:rgba(13,20,38,.78); border:1px solid rgba(56,189,248,.25); border-radius:16px; box-shadow:0 8px 32px rgba(0,0,0,.35); padding:20px; margin:12px 0 18px; }
    .ig-profile-head { display:flex; align-items:center; gap:16px; }
    .ig-avatar { width:88px; height:88px; border-radius:50%; object-fit:cover; border:2px solid rgba(0,240,255,.55); box-shadow:0 0 18px rgba(0,240,255,.18); flex:0 0 88px; }
    .ig-avatar-fallback { display:flex; align-items:center; justify-content:center; color:#00F0FF; background:rgba(0,240,255,.08); font:700 28px 'Space Grotesk',sans-serif; }
    .ig-username { color:#00F0FF; font:600 14px 'JetBrains Mono',monospace; overflow-wrap:anywhere; }
    .ig-full-name { color:#F3F8FF; font:700 22px 'Space Grotesk',sans-serif; margin-top:4px; overflow-wrap:anywhere; }
    .ig-bio { color:#C3D2E5; white-space:pre-wrap; margin:16px 0; overflow-wrap:anywhere; }
    .ig-profile-stats { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin:14px 0; }
    .ig-stat { background:rgba(5,8,17,.45); border:1px solid rgba(56,189,248,.15); border-radius:12px; padding:12px; text-align:center; }
    .ig-stat-value { color:#E8F2FF; font:700 18px 'JetBrains Mono',monospace; }
    .ig-stat-label { color:#94A3B8; font:500 11px 'Space Grotesk',sans-serif; margin-top:3px; }
    .ig-profile-link { color:#00F0FF; font:600 13px 'Space Grotesk',sans-serif; text-decoration:none; }
    .ig-profile-link:hover { text-decoration:underline; }
    @media (max-width:560px) { .ig-profile-card {padding:15px;} .ig-avatar {width:68px;height:68px;flex-basis:68px;} .ig-full-name {font-size:18px;} .ig-profile-stats {gap:6px;} .ig-stat {padding:9px 5px;} .ig-stat-value {font-size:15px;} }
    div.stButton > button { border-radius:10px; border:1px solid rgba(56,189,248,.30); background:rgba(11,19,36,.92); color:#CDEEFF; }
    div.stButton > button:hover { border-color:#00F0FF; color:#00F0FF; box-shadow:0 0 16px rgba(0,240,255,.14); }
    div.stButton > button[kind="primary"] { background:linear-gradient(90deg,rgba(8,145,178,.34),rgba(91,33,182,.32)); border:1px solid rgba(0,240,255,.48); }
    a.same-tab-oauth-link { display:block; box-sizing:border-box; width:100%; padding:.5rem 1rem; border:1px solid rgba(56,189,248,.30); border-radius:10px; background:rgba(11,19,36,.92); color:#CDEEFF!important; text-align:center; text-decoration:none!important; }
    a.same-tab-oauth-link:hover { border-color:#00F0FF; color:#00F0FF!important; box-shadow:0 0 16px rgba(0,240,255,.14); }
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
        "INSTAGRAM_API_VERSION": ("instagram", "api_version"),
        "YOUTUBE_API_KEY": ("youtube", "api_key"),
    }
    if key in nested_map:
        section, field = nested_map[key]
        try:
            value = st.secrets.get(section, {}).get(field)
            if value not in (None, ""):
                return value
        except Exception:
            # Missing secrets.toml also raises while resolving nested keys.
            pass
    value = os.getenv(key)
    return value if value not in (None, "") else None


def get_credentials() -> dict:
    names = [
        "META_ACCESS_TOKEN", "IG_BUSINESS_ACCOUNT_ID", "IG_BUSINESS_USERNAME", "META_API_VERSION",
        "INSTAGRAM_API_VERSION", "INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_USERNAME",
        "INSTAGRAM_ACCOUNT_ID", "INSTAGRAM_ACCOUNTS", "INSTAGRAM_SEARCH_SOURCE_USERNAME",
        "APIFY_API_TOKEN", "APIFY_INSTAGRAM_ACTOR_ID", "X_BEARER_TOKEN", "YOUTUBE_API_KEY",
        "REDDIT_ACCESS_TOKEN", "REDDIT_USER_AGENT",
    ]
    saved = st.session_state.get("connected_tokens", {})
    persistent_meta = {
        "META_ACCESS_TOKEN", "IG_BUSINESS_ACCOUNT_ID", "IG_BUSINESS_USERNAME",
        "INSTAGRAM_SEARCH_SOURCE_USERNAME",
    }
    return {
        name: (_secret_value(name) or saved.get(name))
        if name in persistent_meta
        else (saved.get(name) or _secret_value(name))
        for name in names
    }


def _instagram_oauth_settings() -> dict:
    return {
        "app_id": _secret_value("INSTAGRAM_APP_ID"),
        "app_secret": _secret_value("INSTAGRAM_APP_SECRET"),
        "redirect_uri": _secret_value("INSTAGRAM_REDIRECT_URI") or APP_PUBLIC_URL,
        "api_version": _secret_value("INSTAGRAM_API_VERSION") or "v27.0",
    }


def _meta_business_oauth_settings() -> dict:
    return {
        "app_id": _secret_value("META_APP_ID"),
        "app_secret": _secret_value("META_APP_SECRET"),
        "redirect_uri": _secret_value("META_REDIRECT_URI") or APP_PUBLIC_URL,
        "api_version": _secret_value("META_API_VERSION") or "v27.0",
        "config_id": _secret_value("META_LOGIN_CONFIG_ID"),
        "page_id": _secret_value("META_PAGE_ID") or DEFAULT_META_PAGE_ID,
    }


def _meta_business_authorization_link() -> str | None:
    settings = _meta_business_oauth_settings()
    if not settings["app_id"] or not settings["app_secret"] or not settings["config_id"]:
        return None
    session_nonce = st.session_state.setdefault("meta_oauth_nonce", py_secrets.token_urlsafe(24))
    return meta_authorization_url(
        str(settings["app_id"]),
        str(settings["app_secret"]),
        str(settings["redirect_uri"]),
        str(session_nonce),
        str(settings["api_version"]),
        config_id=str(settings["config_id"]),
    )


def _oauth_link_button(label: str, url: str) -> None:
    """Open a provider's OAuth page in a new tab using Streamlit's link widget."""
    st.link_button(label, url, use_container_width=True)


def _same_tab_oauth_button(label: str, url: str) -> None:
    """Keep the Instagram self-profile flow in the current tab."""
    safe_label = html.escape(label)
    safe_url = html.escape(url, quote=True)
    st.markdown(
        f'<a class="same-tab-oauth-link" href="{safe_url}" target="_top" role="button">{safe_label}</a>',
        unsafe_allow_html=True,
    )


@st.fragment(run_every=240)
def _meta_connect_button(label: str, caption: str) -> None:
    """Refresh the short-lived Meta OAuth link automatically while the app is open."""
    login_link = _meta_business_authorization_link()
    if login_link:
        st.caption(caption)
        _oauth_link_button(label, login_link)
    else:
        st.info(
            "Meta sign-in needs META_APP_ID, META_APP_SECRET, and "
            "META_LOGIN_CONFIG_ID in Streamlit Secrets."
        )


@st.fragment(run_every=240)
def _keep_meta_session_active() -> None:
    """Keep an in-app Meta login available during a long, open browser session."""
    if st.session_state.get("connected_tokens", {}).get("META_ACCESS_TOKEN"):
        st.session_state["meta_session_last_active"] = time.time()
    st.empty()


def _handle_meta_business_oauth_callback():
    """Connect the Facebook Login account and resolve the selected IG source Page."""
    params = st.query_params
    code = str(params.get("code", "") or "").split("#", 1)[0]
    state = str(params.get("state", "") or "")
    provider_error = str(params.get("error", "") or "")
    if not state.startswith("meta.") or (not code and not provider_error):
        return

    settings = _meta_business_oauth_settings()
    try:
        if not settings["app_id"] or not settings["app_secret"]:
            raise MetaOAuthError("Meta sign-in is not configured. Add META_APP_ID and META_APP_SECRET to Streamlit Secrets.")
        if not verify_meta_state(state, str(settings["app_secret"])):
            raise MetaOAuthError("Meta sign-in expired or could not be verified. Please connect again.")
        if provider_error or not code:
            raise MetaOAuthError("Meta sign-in was cancelled or denied. You can try connecting again.")

        source = complete_meta_login(
            code,
            str(settings["app_id"]),
            str(settings["app_secret"]),
            str(settings["redirect_uri"]),
            INSTAGRAM_SEARCH_SOURCE_USERNAME,
            str(settings["api_version"]),
            page_id=str(settings["page_id"]),
        )
        saved = dict(st.session_state.get("connected_tokens", {}))
        saved.update({
            "META_ACCESS_TOKEN": source["token"],
            "IG_BUSINESS_ACCOUNT_ID": source["account_id"],
            "IG_BUSINESS_USERNAME": source["username"],
            "INSTAGRAM_SEARCH_SOURCE_USERNAME": INSTAGRAM_SEARCH_SOURCE_USERNAME,
        })
        st.session_state["connected_tokens"] = saved
        st.session_state["meta_session_last_active"] = time.time()
        st.session_state.pop("last_scan", None)
        st.session_state.pop("manual_result", None)
        st.session_state.pop("lookup_pending", None)
        st.session_state["instagram_oauth_notice"] = (
            "success", f"Connected Meta search source @{source['username']}. You can now search eligible public Business/Creator usernames."
        )
    except MetaOAuthError as exc:
        st.session_state["instagram_oauth_notice"] = ("error", str(exc))
    except Exception:
        st.session_state["instagram_oauth_notice"] = (
            "error", "Meta could not finish connecting. Check the Facebook Login for Business permissions and Page link, then try again."
        )

    st.session_state["meta_oauth_nonce"] = py_secrets.token_urlsafe(24)
    try:
        st.query_params.clear()
    except Exception:
        pass
    st.rerun()


def _handle_instagram_oauth_callback():
    """Complete Instagram Business Login without exposing credentials to the browser."""
    params = st.query_params
    code = str(params.get("code", "") or "").split("#", 1)[0]
    provider_error = str(params.get("error", "") or "")
    if str(params.get("state", "") or "").startswith("meta."):
        return
    if not code and not provider_error:
        return

    settings = _instagram_oauth_settings()
    state = str(params.get("state", "") or "")
    try:
        if not settings["app_id"] or not settings["app_secret"]:
            raise InstagramOAuthError("Instagram sign-in is not ready. The app owner must finish the private Meta OAuth setup.")
        if not verify_state(state, str(settings["app_secret"])):
            raise InstagramOAuthError("Instagram sign-in expired or could not be verified. Please connect again.")
        if provider_error or not code:
            raise InstagramOAuthError("Instagram sign-in was cancelled. You can try connecting again.")

        login = complete_login(
            code,
            str(settings["app_id"]),
            str(settings["app_secret"]),
            str(settings["redirect_uri"]),
            str(settings["api_version"]),
        )
        saved = dict(st.session_state.get("connected_tokens", {}))
        saved.update({
            "INSTAGRAM_ACCESS_TOKEN": login["token"],
            "INSTAGRAM_ACCOUNT_ID": login["account_id"],
            "INSTAGRAM_USERNAME": login["username"],
        })
        st.session_state["connected_tokens"] = saved
        st.session_state.pop("last_scan", None)
        st.session_state.pop("manual_result", None)
        st.session_state.pop("lookup_pending", None)

        target = str(st.session_state.get("account_identifier", "__hari__charan__10")).strip().lstrip("@")
        if login["username"].casefold() == target.casefold():
            st.session_state["instagram_oauth_profile_pending_score"] = login["profile"]
            st.session_state["instagram_oauth_notice"] = (
                "success", f"Connected @{login['username']}. Profile details are loaded for scoring."
            )
        else:
            st.session_state["instagram_oauth_notice"] = (
                "warning",
                f"Connected @{login['username']}, but the search field is @{target}. Instagram Login can read only the account that signed in.",
            )
    except InstagramOAuthError as exc:
        st.session_state["instagram_oauth_notice"] = ("error", str(exc))
    except Exception:
        st.session_state["instagram_oauth_notice"] = (
            "error", "Instagram could not finish connecting. Check the Meta app configuration and try again."
        )

    # Remove the one-time authorization code from the visible app URL.
    try:
        st.query_params.clear()
    except Exception:
        pass
    st.rerun()


def _instagram_authorization_link() -> str | None:
    settings = _instagram_oauth_settings()
    if not settings["app_id"] or not settings["app_secret"]:
        return None
    return authorization_url(
        str(settings["app_id"]),
        str(settings["app_secret"]),
        str(settings["redirect_uri"]),
    )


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
        # Private accounts get a transparent header-only heuristic. Do not run
        # the general classifier on a few fields and present it as fake/real.
        profile["activity"] = {}
        followers = _safe_number(profile.get("followers_count"))
        following = _safe_number(profile.get("following_count"))
        if followers is None or following is None:
            return {
                "fake_score": 0.5,
                "real_score": 0.5,
                "verdict": "UNKNOWN / COUNTS NEEDED",
                "key": "review",
                "score_mode": "private_profile_signals",
                "explanation": "Enter both visible counts to calculate the follower-ratio signal.",
                "reasons": ["No fake/real conclusion can be made without both counts."],
                "profile": profile,
                "coverage": int(bool(str(profile.get("username") or ""))) + int(bool(str(profile.get("bio_text") or "").strip())) + int(followers is not None) + int(following is not None),
                "coverage_total": 4,
            }
        ratio = followers / (following + 1)
        exponent = max(-30, min(30, 8 * (ratio - 0.18)))
        ratio_signal = 100 / (1 + math.exp(exponent))
        username = str(profile.get("username") or "")
        username_chars = [char for char in username if char.isalnum()]
        username_digit_ratio = (
            sum(char.isdigit() for char in username_chars) / len(username_chars)
            if username_chars else 0.0
        )
        username_signal = 100 * min(1.0, max(0.0, (username_digit_ratio - 0.20) / 0.50))
        bio = str(profile.get("bio_text") or "").strip()
        promo_terms = sorted(set(re.findall(
            r"\b(?:airdrop|giveaway|claim|bonus|free|crypto|profit|signals|dm|whatsapp|telegram|investment)\b",
            bio.lower(),
        )))
        bio_signal = min(100.0, 25.0 * len(promo_terms)) if bio else None
        weighted_signals = [(ratio_signal, 0.45), (username_signal, 0.25)]
        if bio_signal is not None:
            weighted_signals.append((bio_signal, 0.30))
        weight_total = sum(weight for _, weight in weighted_signals)
        review_score = sum(signal * weight for signal, weight in weighted_signals) / weight_total / 100
        reasons = [
            f"Follower/following ratio signal: {ratio_signal:.0f}/100.",
            f"Username digit-pattern signal: {username_signal:.0f}/100 ({username_digit_ratio:.0%} digits).",
        ]
        if bio_signal is None:
            reasons.append("No bio was entered, so the bio signal was left out.")
        elif promo_terms:
            reasons.append("Bio keyword signal: " + ", ".join(promo_terms) + ". These words can also appear on legitimate profiles.")
        else:
            reasons.append("No listed promotional keywords were found in the entered bio.")
        reasons.append("Each signal is weak by itself; this score is not proof of a fake account.")
        return {
            "fake_score": review_score,
            "real_score": 1 - review_score,
            "verdict": "PRIVATE PROFILE REVIEW",
            "key": "review",
            "score_mode": "private_profile_signals",
            "explanation": "This review uses visible username, bio, and follower/following counts only. It cannot determine fake versus real with certainty.",
            "reasons": reasons,
            "profile": profile,
            "coverage": 3 + int(bool(bio)),
            "coverage_total": 4,
            "follower_following_ratio": ratio,
            "ratio_signal": ratio_signal,
            "username_signal": username_signal,
            "bio_signal": bio_signal,
        }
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


def _instagram_count(value):
    if value is None or str(value).strip() == "":
        return "Not available"
    try:
        number = float(value)
        if not math.isfinite(number) or number < 0:
            return "Not available"
        return f"{int(number):,}"
    except (TypeError, ValueError):
        return "Not available"


def render_instagram_profile_card(profile: dict):
    username = str(profile.get("username") or "").strip().lstrip("@")
    full_name = str(profile.get("display_name") or "Name not available")
    bio = str(profile.get("bio_text") or "No bio returned by Instagram.")
    profile_url = str(profile.get("profile_url") or f"https://www.instagram.com/{username}/")
    image_url = str(profile.get("profile_picture_url") or "")
    website_url = str(profile.get("website_url") or "").strip()
    image_is_https = urlparse(image_url).scheme == "https"
    website_scheme = urlparse(website_url).scheme.lower()
    if image_is_https:
        avatar_html = f'<img class="ig-avatar" src="{html.escape(image_url, quote=True)}" alt="Instagram profile picture">'
    else:
        initials = html.escape((full_name[:1] or username[:1] or "?").upper())
        avatar_html = f'<div class="ig-avatar ig-avatar-fallback">{initials}</div>'
    stats = [
        ("Followers", profile.get("followers_count")),
        ("Following", profile.get("following_count")),
        ("Posts", profile.get("posts_count")),
    ]
    stats_html = "".join(
        f'<div class="ig-stat"><div class="ig-stat-value">{_instagram_count(value)}</div>'
        f'<div class="ig-stat-label">{html.escape(label)}</div></div>'
        for label, value in stats
    )
    website_html = ""
    if website_url and website_scheme in {"http", "https"}:
        website_html = (
            '<div class="small-note">Website: '
            f'<a class="ig-profile-link" href="{html.escape(website_url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'{html.escape(website_url)}</a></div>'
        )
    source_username = str(profile.get("lookup_source_username") or "").strip().lstrip("@")
    lookup_method = str(profile.get("lookup_method") or "")
    if lookup_method == "apify_public_profile":
        source_note = "Fetched by an unofficial third-party profile-only provider (Apify); counts may be stale or incomplete."
    elif lookup_method == "business_discovery" and source_username:
        source_note = f"Searched through connected @{source_username} using Meta Business Discovery."
    elif source_username:
        source_note = f"Profile read from the connected Instagram account @{source_username}."
    else:
        source_note = "Profile fields returned by Instagram's official API."
    field_map = [
        ("Username", "username"), ("Name", "display_name"), ("Bio", "bio_text"),
        ("Website", "website_url"), ("Profile picture", "profile_picture_url"),
        ("Followers", "followers_count"), ("Following", "following_count"), ("Post count", "posts_count"),
    ]
    received_fields = [
        label for label, key in field_map
        if profile.get(key) is not None and not (isinstance(profile.get(key), str) and not profile.get(key).strip())
    ]
    st.markdown(
        '<div class="ig-profile-card">'
        '<div class="ig-profile-head">'
        f'{avatar_html}<div><div class="ig-username">@{html.escape(username)}</div>'
        f'<div class="ig-full-name">{html.escape(full_name)}</div></div></div>'
        f'<div class="ig-bio">{html.escape(bio)}</div>'
        f'<div class="ig-profile-stats">{stats_html}</div>'
        f'{website_html}'
        f'<a class="ig-profile-link" href="{html.escape(profile_url, quote=True)}" target="_blank" rel="noopener noreferrer">View profile on Instagram ↗</a>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption(source_note)
    st.caption("Data returned: " + (", ".join(received_fields) if received_fields else "No profile fields were returned."))


def render_result(result: dict, source: str, bundle: dict):
    profile = result["profile"]
    private_review = str(result.get("score_mode", "")).startswith("private_")
    username = str(profile.get("username") or st.session_state.get("account_identifier", "account"))
    st.markdown(f'<span class="source-tag">{html.escape(source)}</span>', unsafe_allow_html=True)
    if profile.get("platform") == "Instagram" and source == "LIVE API FETCHED":
        render_instagram_profile_card(profile)
    if private_review:
        st.info("Private-account review uses the visible username and bio plus follower/following counts you entered. No private lists or posts are accessed.")
    elif profile.get("is_private") == 1:
        st.info("Private account mode: only available profile-header fields are used; private posts are not accessed.")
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
        if private_review:
            m1.metric("Profile review signal", f"{fake_percent:.1f}/100")
            m2.metric("Signals used", f"{result['coverage']}/{result['coverage_total']}")
            st.caption("Heuristic only, not a probability or proof. Username patterns and bio words can be normal for real accounts.")
        else:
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
            title={"text": "PRIVATE PROFILE REVIEW" if private_review else "FAKE PATTERN SCORE", "font": {"family": "Space Grotesk", "size": 14, "color": "#AFC2D8"}},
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
        if not private_review:
            _render_signals(profile, username)

    if private_review:
        st.caption("Evidence used: visible username, optional bio, and the two counts entered. This is not a probability or proof.")
    else:
        st.caption(f"Profile evidence coverage: {result['coverage']} of {result['coverage_total']} model inputs. Missing API fields are imputed and may reduce reliability.")


def _safe_number(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(str(value).replace(",", "").strip())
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
            st.caption("Enter the visible username, bio, and counts. The app does not fetch private lists or posts.")
            st.text_input("Profile username", value=identifier.get("username", ""), disabled=True, key="manual_private_username")
            private_bio = st.text_area("Visible profile bio (optional)", key="manual_private_bio", height=80)
            col1, col2 = st.columns(2)
            typed = {
                "followers_count": col1.text_input("Followers", key="manual_followers_count"),
                "following_count": col2.text_input("Following", key="manual_following_count"),
            }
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
        if private:
            followers = _safe_number(typed.get("followers_count"))
            following = _safe_number(typed.get("following_count"))
            if followers is None or following is None:
                st.error("Enter both follower and following counts.")
                return
            profile = {
                "platform": current_platform,
                "username": identifier.get("username", ""),
                "username_digits_ratio": partial_profile.get("username_digits_ratio", 0),
                "bio_text": private_bio.strip() or None,
                "followers_count": followers,
                "following_count": following,
                "is_private": 1,
                "activity": {},
            }
            result = score_profile(profile, bundle)
            st.session_state["manual_result"] = (result, "PRIVATE · PROFILE SIGNALS")
            st.session_state.pop("lookup_pending", None)
            st.rerun()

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
        configured = get_credentials()
        with st.expander("Connect app tokens / API keys", expanded=False):
            st.caption("Connect Instagram from the main page. App credentials stay server-side; never enter an Instagram password here or in chat.")
            with st.form("credential_form"):
                x_token = st.text_input("X API bearer token", type="password", key="input_x_token", placeholder="Optional")
                yt_key = st.text_input("YouTube Data API key", type="password", key="input_yt_key", placeholder="Optional")
                reddit_token = st.text_input("Reddit OAuth access token", type="password", key="input_reddit_token", placeholder="Optional")
                reddit_agent = st.text_input("Reddit User-Agent", key="input_reddit_agent", value="web:fake-social-account-detector:v1.0")
                save = st.form_submit_button("Save for this session", use_container_width=True)
            if save:
                updated = dict(saved)
                for key, value in {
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
        st.markdown("#### Instagram connection")
        oauth_link = _instagram_authorization_link()
        instagram_discovery_ready = bool(credentials.get("META_ACCESS_TOKEN") and credentials.get("IG_BUSINESS_ACCOUNT_ID"))
        instagram_self_ready = bool(
            credentials.get("INSTAGRAM_ACCESS_TOKEN")
            and credentials.get("INSTAGRAM_ACCOUNT_ID")
            and credentials.get("INSTAGRAM_USERNAME")
        )
        if instagram_discovery_ready:
            st.markdown('<div class="status-on">● Instagram Business Discovery · Ready</div>', unsafe_allow_html=True)
            source_username = credentials.get("IG_BUSINESS_USERNAME") or credentials.get("INSTAGRAM_USERNAME")
            if source_username:
                st.caption(f"Search requests run through connected @{source_username}. Eligible public Business/Creator profiles only; personal/private profiles are unavailable.")
            else:
                st.caption("Search supports eligible public Business/Creator profiles. Configure the connected source username so the page can show which account performs lookups.")
            if _secret_value("META_ACCESS_TOKEN") and _secret_value("IG_BUSINESS_ACCOUNT_ID"):
                st.caption("Meta connection is saved in Streamlit Secrets and is available across app sessions. Meta can still expire or revoke access.")
            else:
                st.caption("Meta connection stays active for at least 5 hours while this app tab remains open. Keep this tab open; Meta may still revoke access.")
            if st.button("Disconnect Meta search source", key="disconnect_meta_search", use_container_width=True):
                saved = dict(st.session_state.get("connected_tokens", {}))
                for key in ("META_ACCESS_TOKEN", "IG_BUSINESS_ACCOUNT_ID", "IG_BUSINESS_USERNAME"):
                    saved.pop(key, None)
                st.session_state["connected_tokens"] = saved
                st.session_state.pop("last_scan", None)
                st.rerun()
        elif instagram_self_ready:
            st.markdown(f'<div class="status-on">● Instagram · Connected as @{html.escape(str(credentials.get("INSTAGRAM_USERNAME")))}</div>', unsafe_allow_html=True)
            st.caption("Instagram Login can read only the authorized professional account. Searching other accounts needs the Meta connection below.")
            if st.button("Disconnect this session", key="disconnect_instagram_session", use_container_width=True):
                saved = dict(st.session_state.get("connected_tokens", {}))
                for key in ("INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_ACCOUNT_ID", "INSTAGRAM_USERNAME"):
                    saved.pop(key, None)
                st.session_state["connected_tokens"] = saved
                st.session_state.pop("last_scan", None)
                st.rerun()
        if not instagram_discovery_ready:
            st.markdown('<div class="status-off">○ Instagram Business Discovery · Not connected</div>', unsafe_allow_html=True)
            _meta_connect_button(
                "Connect Meta account for profile search",
                "Meta opens in a new tab. Approve there; the app connection status appears in that tab.",
            )
        if oauth_link and not instagram_self_ready:
            st.caption("Optional: Instagram Login reads only the account that signs in; it cannot search other profiles.")
            _same_tab_oauth_button("Connect own Instagram profile", oauth_link)
        if credentials.get("META_ACCESS_TOKEN"):
            st.caption("Meta access token is used server-side for Instagram Business Discovery and supported Facebook Page lookups.")

        statuses = [
            ("Instagram Business Discovery", instagram_discovery_ready),
            ("Instagram self-profile login", instagram_self_ready),
            ("Apify public-profile fallback", bool(credentials.get("APIFY_API_TOKEN"))),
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
            - **Instagram:** Meta Business Discovery searches eligible public Business/Creator usernames. If `APIFY_API_TOKEN` is configured, an unofficial profile-only Apify actor is the automatic fallback. The searched username is sent to Apify and may use your credits. Private profiles are not accessed; posts, captions, and images are not requested.
            - **Facebook:** the connector supports Pages, not personal profiles.
            - **X / YouTube:** API credentials, quotas, and scopes must be enabled for your developer project.
            - **Reddit:** this app uses OAuth and a descriptive User-Agent.
            - **TikTok / LinkedIn:** official profile APIs do not allow arbitrary public-account lookups from this app.

            API credentials stay server-side in Streamlit Secrets or environment variables. Without an available lookup provider, the result stays UNKNOWN.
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
    page = str(st.query_params.get("page", "") or "").strip().casefold()
    if page == "privacy":
        st.title("Privacy Policy")
        st.caption("Fake Social Media Account Detecting System · Last updated 22 November 2026")
        st.markdown((APP_DIR / "PRIVACY_POLICY.md").read_text(encoding="utf-8"))
        st.markdown(f"[Return to the account checker]({APP_PUBLIC_URL})")
        return
    if page == "data-deletion":
        st.title("Data Deletion Instructions")
        st.caption("Fake Social Media Account Detecting System")
        st.markdown((APP_DIR / "DATA_DELETION.md").read_text(encoding="utf-8"))
        st.markdown(f"[Return to the account checker]({APP_PUBLIC_URL})")
        return

    if st.session_state.get("ui_revision") != "instagram-profile-lookup-v5":
        for key in ("account_identifier", "manual_result", "last_scan", "lookup_pending", "demo_profile_pending", "run_demo_now"):
            st.session_state.pop(key, None)
        st.session_state["platform_hint"] = "Instagram"
        st.session_state["account_identifier"] = "__hari__charan__10"
        st.session_state["ui_revision"] = "instagram-profile-lookup-v5"
    _handle_meta_business_oauth_callback()
    _handle_instagram_oauth_callback()
    if st.session_state.get("connected_tokens", {}).get("META_ACCESS_TOKEN"):
        _keep_meta_session_active()
    bundle = load_model_bundle("profile-text-v2")
    connected_profile = st.session_state.pop("instagram_oauth_profile_pending_score", None)
    if connected_profile:
        scored = score_profile(connected_profile, bundle)
        st.session_state["last_scan"] = (scored, "LIVE API FETCHED")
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
        st.caption("Enter a username. The app fetches profile details automatically through Meta; if Meta cannot return them, it uses the optional public-profile fallback when configured.")
        auth_link = _instagram_authorization_link()
        credentials = get_credentials()
        apify_ready = bool(credentials.get("APIFY_API_TOKEN"))
        discovery_ready = bool(credentials.get("META_ACCESS_TOKEN") and credentials.get("IG_BUSINESS_ACCOUNT_ID"))
        discovery_source = credentials.get("IG_BUSINESS_USERNAME") or credentials.get("INSTAGRAM_USERNAME")
        if discovery_ready and discovery_source and str(discovery_source).lstrip("@").casefold() == INSTAGRAM_SEARCH_SOURCE_USERNAME.casefold():
            st.success(f"Search source connected as @{INSTAGRAM_SEARCH_SOURCE_USERNAME}. Eligible public Business/Creator targets can be searched through this account.")
        elif discovery_ready:
            configured_name = str(discovery_source or "not identified").lstrip("@")
            st.warning(f"Meta Business Discovery is configured for @{configured_name}, but this web app is set to use @{INSTAGRAM_SEARCH_SOURCE_USERNAME}. Connect the correct source account before searching.")
        elif apify_ready:
            st.info("Meta is not connected. Public Instagram lookups will use the configured third-party profile service automatically; private profiles are unavailable.")
        else:
            st.info(f"To search other accounts through @{INSTAGRAM_SEARCH_SOURCE_USERNAME}, Meta Business Discovery must be enabled for this professional account and its linked Facebook Page. Instagram Login alone reads only the account that signed in.")
        if apify_ready:
            st.warning("Fallback lookup sends the username to Apify, an unofficial provider. Searches may use your Apify credits. Public profiles only; private profiles are not accessed.")
        instagram_self_ready = bool(
            credentials.get("INSTAGRAM_ACCESS_TOKEN")
            and credentials.get("INSTAGRAM_ACCOUNT_ID")
            and credentials.get("INSTAGRAM_USERNAME")
        )
        if instagram_self_ready:
            st.success(f"Instagram profile connected as @{credentials['INSTAGRAM_USERNAME']}. Its own profile can be read; other-account searches require Business Discovery through @{INSTAGRAM_SEARCH_SOURCE_USERNAME}.")
        if not discovery_ready:
            _meta_connect_button(
                "Connect Meta account to search profiles",
                "Meta opens in a new tab. Approve there; the app connection status appears in that tab. This app reads profile fields only; it does not fetch posts or insights.",
            )
        if auth_link and not instagram_self_ready:
            st.caption("Optional: Instagram Login connects only its own profile. It cannot search other accounts.")
            _same_tab_oauth_button("Connect own Instagram profile", auth_link)

        with st.expander("What Instagram data can this search return?"):
            st.markdown(f"""
            Searches use **@{INSTAGRAM_SEARCH_SOURCE_USERNAME}** as the connected source. For another account, Meta Business Discovery can return the target's **username, profile name, bio, website, profile picture, follower count, following count, and total post/media count** when available. Some fields may be unavailable.

            Meta login uses the app's saved Facebook Login for Business configuration. The app reads only the profile fields needed for screening; it does not fetch posts, captions, images, or insight metrics. The screening score uses available **username/name/bio patterns, follower/following counts, post count, profile-picture presence, and website presence**. Only eligible public Business/Creator target usernames are searchable; private/personal accounts and numeric IDs are not supported.
            """)

        oauth_notice = st.session_state.pop("instagram_oauth_notice", None)
        if oauth_notice:
            level, message = oauth_notice
            getattr(st, level if level in {"success", "warning", "error", "info"} else "info")(message)

        with st.form("account_lookup_form"):
            c1, c2 = st.columns([3, 1])
            platform_hint = c2.selectbox("Platform", ["Auto-detect"] + PLATFORMS, key="platform_hint")
            instagram_mode = platform_hint == "Instagram"
            input_label = "Instagram username" if instagram_mode else "Paste Profile URL, @Username, or Account ID"
            input_placeholder = "Enter Instagram username (e.g., username)" if instagram_mode else "Profile URL, @Username, or account ID"
            target = c1.text_input(input_label, key="account_identifier", placeholder=input_placeholder)
            button_label = "Search Profile" if instagram_mode else "🔍 Connect & Check Account"
            submitted = st.form_submit_button(button_label, type="primary", use_container_width=True)

        request_check = submitted

        if request_check:
            st.session_state.pop("manual_result", None)
            st.session_state.pop("last_scan", None)
            for key in (
                "manual_private", "manual_followers_count", "manual_following_count",
                "manual_posts_count", "manual_account_age_days", "manual_bio_length",
                "manual_private_username", "manual_private_bio",
                "manual_pic", "manual_url", "manual_verified", "manual_display_name", "manual_bio_text",
            ):
                st.session_state.pop(key, None)
            try:
                identifier = parse_account_identifier(target, platform_hint)
                spinner_label = "Searching Instagram profile…" if identifier["platform"] == "Instagram" else f"Looking up {identifier['platform']} account through its official API…"
                with st.spinner(spinner_label):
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
            if identifier.get("platform") == "Instagram":
                st.error(error)
                st.info(
                    "For private accounts, automatic lookup is unavailable. Enter the visible username, optional bio, and follower/following counts below for a limited review signal. For public accounts, APIFY_API_TOKEN enables the profile lookup fallback."
                )
                manual_override_form(identifier, partial, bundle)
            else:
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
        st.markdown(f"Live Instagram searches first use @{INSTAGRAM_SEARCH_SOURCE_USERNAME} through Meta Business Discovery. If an Apify API token is configured, the app automatically tries its public profile-only service when Meta cannot return data. That third-party service may consume credits and can be unavailable. Private profiles are not accessed. Facebook Pages, X, YouTube, and Reddit also have limited live lookups when credentials and permissions are configured.")
        st.markdown("For a searched Instagram target, the page requests username, profile name, bio, website, profile picture, follower/following counts, and total media count. Meta may omit some fields; the result card lists what was returned and keeps missing values unavailable. The score uses available profile text and counts. Account age, verification status, privacy status, posts, captions, and images are not analyzed.")
        st.markdown("#### Run locally / deploy")
        st.code("python -m venv .venv\n.venv\\Scripts\\activate  # Windows\npython -m pip install -r requirements.txt\npython generate_data.py\npython train_model.py\nstreamlit run app.py", language="powershell")
        st.markdown("For Streamlit Community Cloud, push this project folder to GitHub, select `app.py` as the entrypoint, and add API credentials in the app's **Secrets** settings using `.streamlit/secrets.toml.example` as a guide.")


if __name__ == "__main__":
    st.navigation([st.Page(main, title=APP_NAME, default=True, visibility="hidden"), st.Page("pages/privacy.py", title="Privacy Policy", url_path="privacy", visibility="hidden"), st.Page("pages/data_deletion.py", title="Data Deletion Instructions", url_path="data-deletion", visibility="hidden")], position="hidden").run()
