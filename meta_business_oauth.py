"""Meta Login helpers for connecting an Instagram Business Discovery source."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import threading
import time
from urllib.parse import urlencode

import requests


class MetaOAuthError(RuntimeError):
    """Safe-to-display Meta login or account-discovery error."""

    def __init__(self, message: str, *, code=None, subcode=None, trace=None):
        super().__init__(message)
        self.code = code
        self.subcode = subcode
        self.trace = trace


_pending_states: dict[str, tuple[str, int]] = {}
_pending_states_lock = threading.Lock()


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def create_state(app_secret: str, session_nonce: str) -> str:
    payload = _b64(json.dumps({"exp": int(time.time()) + 600, "nonce": session_nonce}).encode())
    signature = hmac.new(app_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"meta.{payload}.{signature}"


def verify_state(state: str, app_secret: str, expected_nonce: str | None = None) -> bool:
    try:
        prefix, payload, signature = state.split(".", 2)
        if prefix != "meta":
            return False
        expected = hmac.new(app_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return False
        decoded = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        data = json.loads(decoded)
        now = int(time.time())
        nonce = str(data.get("nonce", ""))
        if int(data.get("exp", 0)) < now or not nonce:
            return False
        if expected_nonce is not None:
            return hmac.compare_digest(nonce, expected_nonce)

        # Prefer consuming the in-process record when it exists. Streamlit Cloud
        # can route the OAuth callback to another worker, where this memory-only
        # map is empty. The signed, expiring payload is still a valid state token
        # there because only this app can create its HMAC signature.
        with _pending_states_lock:
            pending = _pending_states.pop(state, None)
        if pending:
            return pending[1] >= now and hmac.compare_digest(nonce, pending[0])
        return True
    except (ValueError, TypeError, json.JSONDecodeError, binascii.Error):
        return False


def _remember_pending_state(state: str, session_nonce: str) -> None:
    """Keep OAuth state available when Streamlit opens Meta in a new tab/session."""
    now = int(time.time())
    with _pending_states_lock:
        expired = [key for key, (_, expires_at) in _pending_states.items() if expires_at < now]
        for key in expired:
            _pending_states.pop(key, None)
        _pending_states[state] = (session_nonce, now + 600)


def consume_pending_state(state: str, app_secret: str) -> bool:
    """Verify signed OAuth state across Streamlit workers and consume local state."""
    return verify_state(state, app_secret)


def authorization_url(
    app_id: str,
    app_secret: str,
    redirect_uri: str,
    session_nonce: str,
    api_version: str = "v27.0",
    *,
    config_id: str,
) -> str:
    state = create_state(app_secret, session_nonce)
    _remember_pending_state(state, session_nonce)
    params = {
        "client_id": app_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "state": state,
    }
    # Facebook Login for Business configurations carry the approved asset and
    # permission set. Meta recommends config_id instead of requesting scopes
    # directly; direct scopes caused this app's invalid-scope login error.
    if not config_id.strip():
        raise ValueError("Set META_LOGIN_CONFIG_ID to a Facebook Login for Business configuration.")
    params["config_id"] = config_id.strip()
    params["override_default_response_type"] = "true"
    return f"https://www.facebook.com/{api_version}/dialog/oauth?{urlencode(params)}"


def _request_json(method: str, url: str, *, params: dict, message: str) -> dict:
    try:
        response = requests.request(method, url, params=params, timeout=25)
        payload = response.json()
    except requests.RequestException as exc:
        raise MetaOAuthError(
            "The app could not reach Meta during sign-in. Try again; if it repeats, check Streamlit Cloud network access."
        ) from exc
    except ValueError as exc:
        raise MetaOAuthError("Meta returned an unreadable sign-in response. Please connect again.") from exc
    if not response.ok or not isinstance(payload, dict) or payload.get("error"):
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            # Meta's error response does not include the app secret or OAuth code.
            # Show only the public error identifiers, never request parameters.
            code = error.get("code")
            subcode = error.get("error_subcode")
            trace = error.get("fbtrace_id")
            details = []
            if code is not None:
                details.append(f"Meta code {code}")
            if subcode is not None:
                details.append(f"subcode {subcode}")
            if trace:
                details.append(f"reference {str(trace)[:48]}")

            if str(code) == "100" and str(subcode) == "36008":
                hint = "The redirect URL does not match. Set META_REDIRECT_URI to https://fake-social-media-account-detecting-system.streamlit.app/ and register that exact URL in Meta."
            elif str(code) in {"101", "102"}:
                hint = "Check that META_APP_ID and META_APP_SECRET belong to the same Meta app."
            elif str(code) == "190":
                hint = "Meta rejected the access token as expired, revoked, or invalid. If this happens right after login, check the app's token exchange and permissions."
            else:
                hint = "Check that the Meta app ID and secret match, and that the exact redirect URL is registered."

            suffix = f" ({', '.join(details)})" if details else ""
            raise MetaOAuthError(f"{message}{suffix} {hint}", code=code, subcode=subcode, trace=trace)
        raise MetaOAuthError(message)
    return payload


def complete_login(
    code: str,
    app_id: str,
    app_secret: str,
    redirect_uri: str,
    source_username: str,
    api_version: str = "v27.0",
    *,
    page_id: str | None = None,
) -> dict:
    """Exchange OAuth code and find the source Instagram account linked to a Page."""
    token_payload = _request_json(
        "GET",
        f"https://graph.facebook.com/{api_version}/oauth/access_token",
        params={
            "client_id": app_id,
            "client_secret": app_secret,
            "redirect_uri": redirect_uri,
            "code": code,
        },
        message="Meta sign-in failed. Check the app ID, app secret, redirect URL, and Facebook Login settings.",
    )
    short_token = token_payload.get("access_token")
    if not short_token:
        raise MetaOAuthError("Meta did not return an access token. Please connect again.")

    # Try the long-lived token first, but keep the one-use login token as a
    # fallback. Some Business Login configurations return a valid user token
    # that cannot be exchanged with the standard Facebook Login flow.
    long_payload = {}
    long_token = ""
    try:
        long_payload = _request_json(
            "GET",
            f"https://graph.facebook.com/{api_version}/oauth/access_token",
            params={
                "grant_type": "fb_exchange_token",
                "client_id": app_id,
                "client_secret": app_secret,
                "fb_exchange_token": short_token,
            },
            message="Meta sign-in worked, but the secure token exchange failed.",
        )
        long_token = str(long_payload.get("access_token") or "")
    except MetaOAuthError:
        # Continue with the freshly issued token and let the Page request decide
        # whether this Login for Business configuration supports it.
        pass

    token_candidates = []
    for candidate in (long_token, str(short_token)):
        if candidate and candidate not in token_candidates:
            token_candidates.append(candidate)
    if not token_candidates:
        raise MetaOAuthError("Meta did not return a usable access token. Please connect again.")

    target = source_username.strip().lstrip("@").casefold()
    linked_fields = (
        "instagram_business_account{id,username},"
        "connected_instagram_account{id,username},"
        "connected_page_backed_instagram_account{id,username}"
    )
    pages = []
    page_list_errors = []
    page_list_succeeded = False
    selected_user_token = token_candidates[0]
    for candidate_token in token_candidates:
        candidate_pages = []
        next_url = f"https://graph.facebook.com/{api_version}/me/accounts"
        params = {
            "fields": "id,name,access_token,tasks",
            "limit": 100,
            "access_token": candidate_token,
        }
        try:
            for _ in range(10):
                pages_payload = _request_json(
                    "GET",
                    next_url,
                    params=params,
                    message="Meta connected, but the app could not list Pages. Approve Page list access and connect the Page linked to your Instagram professional account.",
                )
                page_list_succeeded = True
                candidate_pages.extend(
                    page for page in pages_payload.get("data", []) if isinstance(page, dict)
                )
                next_url = (pages_payload.get("paging") or {}).get("next")
                if not next_url:
                    break
                params = {}
        except MetaOAuthError as exc:
            page_list_errors.append(exc)
            continue
        if candidate_pages:
            pages = candidate_pages
            selected_user_token = candidate_token
            break
        # Try the other token too; Login for Business may issue a token whose
        # Page list differs from the standard long-lived token.
        pages = candidate_pages
        selected_user_token = candidate_token

    # Some Business Login configurations return an empty /me/accounts list
    # even after the user selected a Page. If this app has a known Page ID,
    # read that Page directly with the same user token. The Page API documents
    # this as valid when the user can perform the required Page tasks.
    direct_page = None
    direct_page_error = None
    direct_page_token = None
    configured_page_id = str(page_id or "").strip()
    if configured_page_id and all(str(page.get("id") or "") != configured_page_id for page in pages):
        for candidate_token in token_candidates:
            try:
                candidate_page = _request_json(
                    "GET",
                    f"https://graph.facebook.com/{api_version}/{configured_page_id}",
                    params={
                        "fields": f"id,name,access_token,{linked_fields}",
                        "access_token": candidate_token,
                    },
                    message="Meta login worked, but the app could not read the selected Facebook Page. Confirm that you approved this Page and your Facebook profile has Page access.",
                )
                if candidate_page.get("id"):
                    direct_page = candidate_page
                    direct_page_token = candidate_token
                    selected_user_token = candidate_token
                    pages.append(candidate_page)
                    break
            except MetaOAuthError as exc:
                direct_page_error = exc

    def linked_accounts(page: dict) -> list[dict]:
        fields = (
            "instagram_business_account",
            "connected_instagram_account",
            "connected_page_backed_instagram_account",
        )
        return [
            account
            for field in fields
            if isinstance((account := page.get(field)), dict) and account.get("id")
        ]

    def resolve_username(account: dict, tokens: list[str]) -> str:
        username = str(account.get("username") or "").strip().lstrip("@")
        if username:
            return username
        account_id = str(account.get("id") or "")
        for token in tokens:
            if not token:
                continue
            try:
                profile = _request_json(
                    "GET",
                    f"https://graph.facebook.com/{api_version}/{account_id}",
                    params={"fields": "username", "access_token": token},
                    message="Meta could not read the linked Instagram username.",
                )
            except MetaOAuthError:
                continue
            username = str(profile.get("username") or "").strip().lstrip("@")
            if username:
                return username
        return ""

    found = None
    for page in pages:
        page_id = str(page.get("id") or "")
        page_token = str(page.get("access_token") or "")
        tokens = []
        for candidate_token in (selected_user_token, direct_page_token, page_token, *token_candidates):
            if candidate_token and candidate_token not in tokens:
                tokens.append(candidate_token)
        accounts = linked_accounts(page)

        # Fetch the Page directly too; Meta can omit linked-account fields from
        # /me/accounts even when it lists the Page successfully.
        if page_id:
            for token in tokens:
                if not token:
                    continue
                try:
                    page_details = _request_json(
                        "GET",
                        f"https://graph.facebook.com/{api_version}/{page_id}",
                        params={"fields": f"id,name,{linked_fields}", "access_token": token},
                        message="Meta could not read the Instagram account linked to this Page.",
                    )
                except MetaOAuthError:
                    continue
                accounts.extend(linked_accounts(page_details))

        seen_ids = set()
        for account in accounts:
            account_id = str(account.get("id") or "")
            if not account_id or account_id in seen_ids:
                continue
            seen_ids.add(account_id)
            username = resolve_username(account, tokens)
            if username.casefold() == target:
                found = {
                    "page_id": page_id,
                    "page_name": str(page.get("name") or ""),
                    "account_id": account_id,
                    "username": username,
                    "token": selected_user_token,
                    "expires_in": long_payload.get("expires_in"),
                }
                break
        if found:
            break

    if not found:
        if direct_page_error and not pages:
            raise MetaOAuthError(
                f"Meta could not read Facebook Page {configured_page_id}. Meta error: {direct_page_error}. Confirm Page ID and Page access, then reconnect."
            ) from direct_page_error
        if direct_page:
            raise MetaOAuthError(
                f"Meta read the selected Facebook Page, but did not find @{source_username.lstrip('@')} linked to it as a professional Instagram account. In Page settings, confirm this exact Instagram account is linked, then reconnect."
            )
        if not pages and page_list_errors and not page_list_succeeded:
            last_error = page_list_errors[-1]
            if (
                len(page_list_errors) == len(token_candidates)
                and all(getattr(error, "code", None) == 190 for error in page_list_errors)
            ):
                detail = "Meta rejected the available access token(s) as invalid or expired. Check the app's token exchange."
            else:
                detail = "Check that pages_show_list and pages_read_engagement were approved. If this Page belongs to a Business Portfolio, Meta may also require business_management access."
            raise MetaOAuthError(
                f"Meta login succeeded, but no Facebook Pages were readable. {detail}"
            ) from last_error
        if not pages:
            raise MetaOAuthError(
                "Meta login succeeded, but returned no Facebook Pages. Confirm that you selected the Page and approved pages_show_list and pages_read_engagement. If the Page is managed by a Business Portfolio, Meta may also require business_management access."
            )
        raise MetaOAuthError(
            f"Meta login succeeded, and {len(pages)} Page(s) were readable, but Meta did not return @{source_username.lstrip('@')} as a linked professional Instagram account. Confirm the exact Instagram account is linked to one of those Pages and your Facebook profile has Page task access."
        )
    return found
