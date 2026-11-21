"""Server-side Instagram Business Login helpers for Streamlit sessions."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from urllib.parse import urlencode

import requests


class InstagramOAuthError(RuntimeError):
    """Safe-to-display Instagram login or profile-fetch error."""


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def create_state(app_secret: str) -> str:
    """Create a signed, time-limited state value so callback data can be verified."""
    payload = _b64(json.dumps({"exp": int(time.time()) + 600, "nonce": secrets.token_urlsafe(18)}).encode())
    signature = hmac.new(app_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def verify_state(state: str, app_secret: str) -> bool:
    try:
        payload, signature = state.split(".", 1)
        expected = hmac.new(app_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return False
        decoded = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        return int(json.loads(decoded).get("exp", 0)) >= int(time.time())
    except (ValueError, TypeError, json.JSONDecodeError):
        return False


def authorization_url(app_id: str, app_secret: str, redirect_uri: str) -> str:
    params = {
        "client_id": app_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "instagram_business_basic",
        "state": create_state(app_secret),
        "enable_fb_login": "0",
    }
    return f"https://www.instagram.com/oauth/authorize?{urlencode(params)}"


def _response_json(response: requests.Response, message: str) -> dict:
    try:
        payload = response.json()
    except ValueError as exc:
        raise InstagramOAuthError(message) from exc
    if not response.ok or not isinstance(payload, dict):
        raise InstagramOAuthError(message)
    if payload.get("error") or payload.get("error_message"):
        raise InstagramOAuthError(message)
    return payload


def complete_login(code: str, app_id: str, app_secret: str, redirect_uri: str, api_version: str = "v27.0") -> dict:
    """Exchange an OAuth code server-side, then fetch the authorized profile only."""
    try:
        response = requests.post(
            "https://api.instagram.com/oauth/access_token",
            data={
                "client_id": app_id,
                "client_secret": app_secret,
                "grant_type": "authorization_code",
                "redirect_uri": redirect_uri,
                "code": code,
            },
            timeout=20,
        )
    except requests.RequestException as exc:
        raise InstagramOAuthError("Instagram sign-in could not reach Meta. Try again.") from exc
    token_payload = _response_json(response, "Instagram sign-in was rejected. Check the app ID, redirect URL, and login settings.")
    if isinstance(token_payload.get("data"), list):
        token_payload = token_payload["data"][0] if token_payload["data"] else {}
    short_token = token_payload.get("access_token")
    account_id = token_payload.get("user_id") or token_payload.get("id")
    if not short_token or not account_id:
        raise InstagramOAuthError("Instagram did not return an account token. Please connect again.")

    try:
        response = requests.get(
            "https://graph.instagram.com/access_token",
            params={
                "grant_type": "ig_exchange_token",
                "client_secret": app_secret,
                "access_token": short_token,
            },
            timeout=20,
        )
    except requests.RequestException as exc:
        raise InstagramOAuthError("Instagram sign-in succeeded, but the secure token exchange failed. Please reconnect.") from exc
    long_token = _response_json(response, "Instagram sign-in succeeded, but Meta could not create a long-lived token. Please reconnect.").get("access_token")
    if not long_token:
        raise InstagramOAuthError("Meta did not return a long-lived Instagram token. Please reconnect.")

    fields = "id,username,name,biography,followers_count,follows_count,media_count,profile_picture_url,website"
    try:
        response = requests.get(
            f"https://graph.instagram.com/{api_version}/{account_id}",
            params={"fields": fields, "access_token": long_token},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise InstagramOAuthError("Instagram connected, but profile details could not be loaded. Please reconnect and try again.") from exc
    profile = _response_json(response, "Instagram connected, but profile details could not be loaded. Check the Instagram API permissions.")
    if not profile.get("username"):
        raise InstagramOAuthError("Instagram returned no username for the connected account.")

    bio = profile.get("biography") or ""
    return {
        "token": long_token,
        "account_id": str(profile.get("id") or account_id),
        "username": str(profile["username"]),
        "profile": {
            "platform": "Instagram",
            "username": str(profile["username"]),
            "username_digits_ratio": sum(char.isdigit() for char in str(profile["username"])) / max(1, sum(char.isalnum() for char in str(profile["username"]))),
            "display_name": profile.get("name") or "",
            "bio_text": bio,
            "bio_length": len(bio),
            "followers_count": profile.get("followers_count"),
            "following_count": profile.get("follows_count"),
            "posts_count": profile.get("media_count"),
            "has_profile_pic": int(bool(profile.get("profile_picture_url"))),
            "has_external_url": int(bool(profile.get("website"))),
            "is_verified": None,
            "is_private": None,
            "account_age_days": None,
            "profile_picture_url": profile.get("profile_picture_url"),
            "website_url": profile.get("website"),
            "profile_url": f"https://www.instagram.com/{profile['username']}/",
            "lookup_source_username": str(profile["username"]),
            "lookup_method": "connected_profile",
            "activity": {"status": "not_requested", "note": "Profile metadata only; no posts or media were fetched."},
        },
    }
