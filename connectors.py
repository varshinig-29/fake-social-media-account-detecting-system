"""Official API connectors for public or explicitly authorized account data.

This module never scrapes profile pages. Providers only return fields that the
current token, API product, and account type are allowed to expose.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from functools import lru_cache
from datetime import datetime, timezone
from urllib.parse import unquote, urlparse

import requests


PLATFORMS = [
    "Instagram", "X", "Facebook", "LinkedIn", "TikTok", "YouTube", "Reddit", "Other"
]
LIVE_API_PLATFORMS = {"Instagram", "X", "Facebook", "YouTube", "Reddit"}
PROFILE_COLUMNS = [
    "platform", "username", "display_name", "bio_text", "username_digits_ratio", "followers_count", "following_count",
    "posts_count", "account_age_days", "has_profile_pic", "bio_length",
    "has_external_url", "is_verified", "is_private",
]


class APIResponseError(RuntimeError):
    def __init__(self, message: str, code=None):
        super().__init__(message)
        self.code = code


@lru_cache(maxsize=128)
def _apify_profile_lookup(actor_id: str, token: str, username: str, cache_key: int):
    """Cache profile lookups briefly to avoid repeat charges without stale flags."""
    endpoint = f"https://api.apify.com/v2/actors/{actor_id}/run-sync-get-dataset-items"
    response = requests.post(
        endpoint,
        params={"clean": "true", "maxItems": 1, "timeout": 120},
        headers={"Authorization": f"Bearer {token}"},
        json={"usernames": [username]},
        timeout=130,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise RuntimeError("The profile lookup service returned an unexpected response.")
    return payload


def _none_or_number(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _age_days(created_at):
    if not created_at:
        return None
    try:
        value = str(created_at).replace("Z", "+00:00")
        created = datetime.fromisoformat(value)
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - created.astimezone(timezone.utc)).days)
    except (TypeError, ValueError):
        return None


def summarize_activity(timestamps):
    """Summarize public post timing only; never retain post bodies or media."""
    parsed = []
    for value in timestamps or []:
        try:
            moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            parsed.append(moment.astimezone(timezone.utc))
        except (TypeError, ValueError):
            continue
    parsed.sort()
    now = datetime.now(timezone.utc)
    gaps = [(later - earlier).total_seconds() / 3600 for earlier, later in zip(parsed, parsed[1:])]
    recent_30 = sum((now - moment).total_seconds() <= 30 * 86400 for moment in parsed)
    daily_bins = {}
    for moment in parsed:
        day = moment.date().isoformat()
        daily_bins[day] = daily_bins.get(day, 0) + 1
    return {
        "sampled_public_items": len(parsed),
        "items_last_30_days": int(recent_30),
        "median_gap_hours": round(statistics.median(gaps), 2) if gaps else None,
        "max_items_in_one_day": max(daily_bins.values(), default=None),
    }


def parse_account_identifier(value: str, platform_hint: str = "Auto-detect") -> dict:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("Enter a username, profile URL, or account ID.")

    text = raw.strip()
    if text.startswith("@"):
        text = text[1:]
    candidate = text
    platform = platform_hint if platform_hint != "Auto-detect" else None
    if platform == "Reddit" and candidate.lower().startswith("u/"):
        candidate = candidate[2:]
    if "://" in text or text.startswith("www."):
        parsed = urlparse(text if "://" in text else f"https://{text}")
        host = parsed.netloc.lower().removeprefix("www.").split(":")[0]
        path = unquote(parsed.path).strip("/")
        parts = [part for part in path.split("/") if part]
        if host in {"instagram.com", "instagr.am"}:
            platform, candidate = "Instagram", (parts[0] if parts else "")
        elif host in {"x.com", "twitter.com", "mobile.twitter.com"}:
            platform, candidate = "X", (parts[0] if parts else "")
        elif host in {"facebook.com", "m.facebook.com", "fb.com"}:
            platform, candidate = "Facebook", (parts[0] if parts else "")
        elif host in {"youtube.com", "m.youtube.com"}:
            platform = "YouTube"
            if len(parts) >= 2 and parts[0].lower() in {"channel", "c", "user"}:
                candidate = parts[1]
            elif parts and parts[0].startswith("@"):
                candidate = parts[0][1:]
            else:
                candidate = parts[0] if parts else ""
        elif host in {"youtu.be"}:
            platform, candidate = "YouTube", (parts[0] if parts else "")
        elif host in {"reddit.com", "old.reddit.com", "www.reddit.com"}:
            platform = "Reddit"
            if len(parts) >= 2 and parts[0].lower() in {"user", "u"}:
                candidate = parts[1]
            else:
                candidate = parts[0] if parts else ""
        elif host in {"linkedin.com", "www.linkedin.com"}:
            platform = "LinkedIn"
            candidate = parts[1] if len(parts) >= 2 and parts[0] == "in" else (parts[0] if parts else "")
        elif host in {"tiktok.com", "www.tiktok.com"}:
            platform = "TikTok"
            candidate = parts[0].lstrip("@") if parts else ""
        else:
            platform = "Other"
            candidate = parts[0] if parts else ""
    candidate = candidate.strip().strip("/").lstrip("@")
    if not candidate:
        raise ValueError("I could not read an account name from that input.")
    if platform is None:
        platform = "Other"
    if platform not in PLATFORMS:
        raise ValueError("Choose a supported platform from the selector.")
    if len(candidate) > 200 or re.search(r"[\x00-\x1f]", candidate):
        raise ValueError("That account identifier does not look valid.")
    if platform == "Instagram" and not candidate.isdigit() and not re.fullmatch(r"[A-Za-z0-9._]{1,30}", candidate):
        raise ValueError("Enter one Instagram username (1–30 letters, numbers, periods, or underscores) or its profile URL. Remove any extra text.")
    return {"platform": platform, "username": candidate, "raw": raw}


def username_digit_ratio(username: str) -> float:
    chars = [char for char in username if char.isalnum()]
    if not chars:
        return 0.0
    return sum(char.isdigit() for char in chars) / len(chars)


def _profile(platform, username, **values):
    profile = {column: None for column in PROFILE_COLUMNS}
    profile.update(values)
    profile["platform"] = platform
    profile["username"] = username
    profile["username_digits_ratio"] = username_digit_ratio(username)
    return profile


class SocialConnectors:
    def __init__(self, credentials: dict | None = None):
        self.credentials = credentials or {}

    def lookup(self, identifier: dict) -> dict:
        platform = identifier["platform"]
        username = identifier["username"]
        if platform not in LIVE_API_PLATFORMS:
            if platform == "TikTok":
                reason = "TikTok's Display API provides data for the OAuth-authorized user, not arbitrary usernames."
            elif platform == "LinkedIn":
                reason = "LinkedIn's restricted profile API does not allow arbitrary public-profile lookups."
            else:
                reason = "No official account lookup connector is configured for this platform."
            return {"ok": False, "platform": platform, "username": username, "error": reason}

        try:
            if platform == "Instagram":
                profile = self._instagram(username)
            elif platform == "Facebook":
                profile = self._facebook(username)
            elif platform == "YouTube":
                profile = self._youtube(username)
            elif platform == "X":
                profile = self._x(username)
            else:
                profile = self._reddit(username)
            return {
                "ok": True,
                "platform": platform,
                "username": profile.get("username") or username,
                "requested_identifier": username,
                "profile": profile,
                "source": (
                    "Third-party public-profile lookup (Apify)"
                    if profile.get("lookup_method") == "apify_public_profile"
                    else "Official platform API"
                ),
            }
        except RuntimeError as exc:
            return {"ok": False, "platform": platform, "username": username, "error": str(exc)}
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in {401, 403}:
                message = "The platform rejected this token or its permissions do not allow this lookup."
            elif status == 404:
                message = "The platform did not find a public account for that identifier."
            elif status == 429:
                message = "The platform API rate limit was reached. Try again later."
            else:
                message = "The platform API could not complete the lookup. Check the API setup and try again."
            return {"ok": False, "platform": platform, "username": username, "error": message}

    def _request_json(self, url, **kwargs):
        response = requests.get(url, timeout=15, **kwargs)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error"):
            error = payload["error"]
            code = error.get("code") if isinstance(error, dict) else None
            if code in {4, 17, 32, 613}:
                raise APIResponseError("The platform API rate limit or access limit was reached.", code=code)
            raise APIResponseError("The platform API returned an account lookup error. Check access and permissions.", code=code)
        return payload

    def _instagram(self, username):
        """Use Meta first, then enrich incomplete public profiles with Apify."""
        try:
            meta_profile = self._instagram_meta(username)
        except (RuntimeError, requests.RequestException) as meta_error:
            if not self.credentials.get("APIFY_API_TOKEN"):
                raise RuntimeError(str(meta_error)) from meta_error
            try:
                return self._instagram_apify(username)
            except (RuntimeError, requests.RequestException) as provider_error:
                raise RuntimeError(
                    "Meta lookup was unavailable, and the public profile lookup service could not return this account. "
                    f"{provider_error}"
                ) from meta_error

        # Meta Business Discovery can return a profile but omit counts needed
        # for scoring. Automatically try the configured public-profile source
        # and use whichever response contains more usable profile fields.
        if self.credentials.get("APIFY_API_TOKEN") and any(
            meta_profile.get(field) is None for field in ("followers_count", "following_count")
        ):
            try:
                apify_profile = self._instagram_apify(username)
            except (RuntimeError, requests.RequestException):
                return meta_profile

            fields = (
                "display_name", "bio_text", "followers_count", "following_count",
                "posts_count", "has_profile_pic", "is_verified", "has_external_url",
            )
            meta_quality = sum(meta_profile.get(field) is not None and meta_profile.get(field) != "" for field in fields)
            apify_quality = sum(apify_profile.get(field) is not None and apify_profile.get(field) != "" for field in fields)
            if apify_quality > meta_quality:
                return apify_profile
        return meta_profile

    def _instagram_apify(self, username):
        """Read public profile metadata only via the configured Apify actor."""
        target = str(username).strip().lstrip("@")
        if not re.fullmatch(r"[A-Za-z0-9._]{1,30}", target):
            raise RuntimeError("Enter a valid Instagram username (not a numeric ID).")

        token = str(self.credentials.get("APIFY_API_TOKEN") or "").strip()
        actor_id = str(
            self.credentials.get("APIFY_INSTAGRAM_ACTOR_ID")
            or "parseforge~instagram-profile-scraper"
        ).strip()
        if not token:
            raise RuntimeError("Instagram profile lookup service is not configured.")
        if not re.fullmatch(r"[A-Za-z0-9~_-]{3,120}", actor_id):
            raise RuntimeError("The configured Instagram profile lookup actor ID is invalid.")

        try:
            # Refresh cached results every five minutes. A private flag can be
            # stale if Instagram temporarily blocks the actor or the account
            # recently changed visibility.
            rows = _apify_profile_lookup(actor_id, token, target, int(time.time() // 300))
        except requests.HTTPError as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            if status in {401, 403}:
                raise RuntimeError("The profile lookup service rejected its API token or actor access.") from exc
            if status == 402:
                raise RuntimeError("Apify needs available credits or billing to run this lookup.") from exc
            if status == 404:
                raise RuntimeError("Apify could not find this actor. Check APIFY_INSTAGRAM_ACTOR_ID in Secrets.") from exc
            if status in {400, 422}:
                raise RuntimeError("Apify rejected the request. Check the actor ID and its input format.") from exc
            if status in {408, 504}:
                raise RuntimeError("The Apify actor timed out. Try again later.") from exc
            if status == 429:
                raise RuntimeError("Profile lookup limit reached. Try again later.") from exc
            if status and status >= 500:
                raise RuntimeError("Apify is temporarily unavailable. Try again later.") from exc
            suffix = f" (HTTP {status})" if status else ""
            raise RuntimeError(f"Apify could not complete this lookup{suffix}. Check the actor run in Apify.") from exc
        except requests.RequestException as exc:
            raise RuntimeError("The Apify request timed out or the service is temporarily unavailable.") from exc

        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Account not found or unavailable. Check the username and try again.")
        data = rows[0]
        if not isinstance(data, dict) or data.get("error"):
            raise RuntimeError("Account not found or unavailable. It may be private or blocked by Instagram.")

        returned_username = str(data.get("username") or data.get("userName") or target).strip().lstrip("@")
        if returned_username.casefold() != target.casefold():
            raise RuntimeError("The lookup service returned a different username; no score was created.")
        private = data.get("isPrivate", data.get("is_private", False))
        if private is True or str(private).strip().lower() in {"true", "1", "yes"}:
            # Do one uncached recheck before refusing the profile. Instagram
            # blocks and stale actor responses can otherwise look like privacy.
            try:
                fresh_rows = _apify_profile_lookup(actor_id, token, target, int(time.time()))
            except (RuntimeError, requests.RequestException):
                fresh_rows = []
            fresh_data = fresh_rows[0] if fresh_rows and isinstance(fresh_rows[0], dict) else None
            if fresh_data and not fresh_data.get("error"):
                data = fresh_data
                returned_username = str(
                    data.get("username") or data.get("userName") or target
                ).strip().lstrip("@")
                if returned_username.casefold() != target.casefold():
                    raise RuntimeError("The lookup service returned a different username; no score was created.")
                private = data.get("isPrivate", data.get("is_private", False))
            if private is True or str(private).strip().lower() in {"true", "1", "yes"}:
                raise RuntimeError(
                    "The lookup provider reports this profile as private or blocked. If it is public, this may be a temporary or stale result; try again later. The app will not score a profile marked private."
                )

        bio = data.get("biography") or data.get("bio") or ""
        picture = (
            data.get("profilePicUrl") or data.get("profile_pic_url")
            or data.get("profile_picture_url") or ""
        )
        website = (
            data.get("externalUrl") or data.get("external_url")
            or data.get("website") or ""
        )
        profile = _profile(
            "Instagram",
            returned_username,
            display_name=data.get("fullName") or data.get("full_name") or data.get("name") or "",
            bio_text=bio,
            followers_count=_none_or_number(data.get("followerCount", data.get("followers_count"))),
            following_count=_none_or_number(data.get("followsCount", data.get("following_count"))),
            posts_count=_none_or_number(data.get("postsCount", data.get("media_count"))),
            has_profile_pic=int(bool(picture)),
            is_private=0,
            is_verified=int(bool(data.get("isVerified", data.get("is_verified", False)))),
            bio_length=len(bio),
            has_external_url=int(bool(website)),
        )
        profile.update({
            "profile_picture_url": picture,
            "website_url": website,
            "profile_url": f"https://www.instagram.com/{returned_username}/",
            "lookup_method": "apify_public_profile",
            "activity": {
                "status": "not_requested",
                "note": "Third-party profile metadata only; no posts, captions, or images were requested.",
            },
        })
        return profile

    def _instagram_meta(self, username):
        target = str(username).strip()
        # Business Discovery takes a username (not an arbitrary numeric Instagram
        # ID). Validate before embedding it in Graph API's nested-field expression.
        if not re.fullmatch(r"[A-Za-z0-9._]{1,30}", target):
            if target.isdigit():
                raise RuntimeError(
                    "Meta can look up a connected account by its numeric ID, but Business Discovery searches other accounts by username. Enter the Instagram @username or profile URL."
                )
            raise RuntimeError("Enter a valid Instagram username (letters, numbers, periods, or underscores).")

        instagram_token = self.credentials.get("INSTAGRAM_ACCESS_TOKEN")
        meta_token = self.credentials.get("META_ACCESS_TOKEN")
        if not instagram_token and not meta_token:
            raise RuntimeError(
                "Instagram is not connected yet. Use the Connect Instagram account button on the page to authorize the account being checked. This requires an eligible Business/Creator account. Searching a different public professional account requires Business Discovery access; private and personal profiles are unavailable."
            )

        accounts = self.credentials.get("INSTAGRAM_ACCOUNTS") or []
        if isinstance(accounts, str):
            try:
                accounts = json.loads(accounts)
            except json.JSONDecodeError:
                accounts = []
        if not isinstance(accounts, list):
            accounts = []
        matching_account = next(
            (
                account for account in accounts
                if isinstance(account, dict)
                and (
                    str(account.get("username", "")).casefold() == target.casefold()
                    or str(account.get("id", "")) == target
                )
                and account.get("id")
            ),
            None,
        )
        configured_account_id = self.credentials.get("IG_BUSINESS_ACCOUNT_ID")
        if not matching_account and configured_account_id and str(configured_account_id) == target:
            matching_account = {
                "id": str(configured_account_id),
                "username": self.credentials.get("IG_BUSINESS_USERNAME") or target,
            }
        if not matching_account:
            fallback_username = self.credentials.get("INSTAGRAM_USERNAME")
            fallback_id = self.credentials.get("INSTAGRAM_ACCOUNT_ID")
            if fallback_username and fallback_id and (
                str(fallback_username).casefold() == target.casefold() or str(fallback_id) == target
            ):
                matching_account = {"id": str(fallback_id), "username": str(fallback_username)}
        if not matching_account and target.isdigit():
            raise RuntimeError(
                "This numeric Instagram ID is not one of the accounts connected to the app. Meta Business Discovery searches other eligible accounts by @username, not by arbitrary numeric ID. Enter the profile URL or @username."
            )
        version = self.credentials.get("META_API_VERSION") or self.credentials.get("INSTAGRAM_API_VERSION", "v27.0")
        fields = "id,username,name,biography,followers_count,follows_count,media_count,profile_picture_url,website"
        lookup_method = "connected_profile"
        lookup_source_username = None
        if matching_account:
            # Instagram Login is scoped to the account that authorized it. Use
            # that token only when the requested target is that exact account.
            own_username = self.credentials.get("INSTAGRAM_USERNAME")
            own_id = self.credentials.get("INSTAGRAM_ACCOUNT_ID")
            is_instagram_login_target = bool(
                instagram_token
                and own_id
                and str(matching_account.get("id")) == str(own_id)
                and own_username
                and str(own_username).casefold() == target.casefold()
            )
            if is_instagram_login_target:
                token = instagram_token
                host = "graph.instagram.com"
            elif meta_token:
                token = meta_token
                host = "graph.facebook.com"
            else:
                raise RuntimeError(
                    "Instagram Login can read only the account that authorized it. Connect the searched account, or configure Business Discovery to search another eligible public Business/Creator profile."
                )
            lookup_source_username = str(matching_account.get("username") or own_username or target).lstrip("@")
            url = f"https://{host}/{version}/{matching_account['id']}"
            payload = self._request_json(url, params={"fields": fields, "access_token": token})
            if isinstance(payload.get("data"), list):
                data = payload["data"][0] if payload["data"] else {}
            else:
                data = payload
        else:
            # Official Business Discovery can return profile fields for another
            # public Business/Creator account. It does not return personal/private
            # profiles and it cannot resolve arbitrary numeric IDs.
            if not meta_token:
                raise RuntimeError(
                    "Instagram Login can read only the connected account. To search another public professional profile, Business Discovery must be configured."
                )
            token = meta_token
            expected_source = str(
                self.credentials.get("INSTAGRAM_SEARCH_SOURCE_USERNAME") or "__hari__charan__10"
            ).strip().lstrip("@")
            requester = next(
                (
                    account for account in accounts
                    if isinstance(account, dict)
                    and account.get("id")
                    and str(account.get("username", "")).lstrip("@").casefold() == expected_source.casefold()
                ),
                None,
            )
            if configured_account_id:
                configured_username = (
                    self.credentials.get("IG_BUSINESS_USERNAME")
                    or self.credentials.get("INSTAGRAM_USERNAME")
                    or (requester.get("username") if requester else "")
                )
                requester = {
                    "id": str(configured_account_id),
                    "username": configured_username,
                }
            if requester is None:
                raise RuntimeError(
                    f"Business Discovery needs the Facebook Login for Business token and source account ID for @{expected_source}. Configure META_ACCESS_TOKEN, IG_BUSINESS_ACCOUNT_ID, and IG_BUSINESS_USERNAME in Streamlit Secrets. Instagram Login alone cannot search other accounts."
                )
            source_username = str(requester.get("username") or "").strip().lstrip("@")
            if not source_username:
                raise RuntimeError(
                    f"Meta Business Discovery has no source username configured. Set IG_BUSINESS_USERNAME to @{expected_source} so the page can verify which account performs searches."
                )
            if source_username.casefold() != expected_source.casefold():
                raise RuntimeError(
                    f"The connected search source is @{source_username}, but this app is set to search through @{expected_source}. Connect the requested source account first."
                )
            lookup_source_username = source_username
            lookup_method = "business_discovery"
            discovery_fields = "username,name,biography,followers_count,follows_count,media_count,profile_picture_url,website"
            expression = f"business_discovery.username({target}){{{discovery_fields}}}"
            url = f"https://graph.facebook.com/{version}/{requester['id']}"
            try:
                payload = self._request_json(
                    url,
                    params={"fields": expression, "access_token": token},
                )
            except APIResponseError as exc:
                if exc.code in {4, 17, 32, 613}:
                    raise RuntimeError("Instagram lookup rate limit reached. Try again later.") from exc
                if exc.code == 190:
                    raise RuntimeError("The Meta Instagram access token expired or was rejected. Reconnect the professional account.") from exc
                if exc.code in {100, 803}:
                    raise RuntimeError(
                        "Account not found or unavailable. It may be private, personal, age-restricted, or not a public Business/Creator profile."
                    ) from exc
                raise RuntimeError(
                    "Meta denied this Instagram lookup. Check the app's Business Discovery permissions and configuration."
                ) from exc
            except requests.RequestException as exc:
                response = getattr(exc, "response", None)
                error_payload = {}
                if response is not None:
                    try:
                        error_payload = response.json().get("error", {})
                    except (ValueError, AttributeError):
                        pass
                error_code = error_payload.get("code") if isinstance(error_payload, dict) else None
                if error_code in {4, 17, 32, 613} or getattr(response, "status_code", None) == 429:
                    raise RuntimeError("Meta Business Discovery rate/access limit reached. Try again later.") from exc
                if error_code == 190:
                    raise RuntimeError("The Meta Instagram access token expired or was rejected. Reconnect the professional account.") from exc
                if error_code in {100, 803}:
                    raise RuntimeError(
                        "Account not found or unavailable. It may be private, personal, age-restricted, or not a public Business/Creator profile."
                    ) from exc
                raise RuntimeError(
                    "Meta denied Business Discovery. This lookup requires Facebook Login for Business with instagram_basic and pages_read_engagement enabled for the app. No posts or media were requested."
                ) from exc
            except RuntimeError as exc:
                if "account lookup error" in str(exc).lower():
                    raise RuntimeError(
                        "Meta denied Business Discovery. This lookup requires Facebook Login for Business with instagram_basic and pages_read_engagement enabled for the app. No posts or media were requested."
                    ) from exc
                raise
            data = payload.get("business_discovery") or {}
            if not data:
                raise RuntimeError(
                    "Account not found or unavailable. It may be private, personal, age-restricted, or not a public Business/Creator profile."
                )
        connected_username = data.get("username")
        if not connected_username:
            raise RuntimeError("Meta returned no username for this profile. Check that Business Discovery access is enabled for this connected account.")
        returned_id = str(data.get("id") or "")
        if connected_username.casefold() != target.casefold() and matching_account and returned_id != target and returned_id != str(matching_account["id"]):
            raise RuntimeError(
                f"Meta returned @{connected_username}, which does not match the requested account. Check the connected profile ID."
            )
        bio = data.get("biography") or ""
        result = _profile(
            "Instagram", connected_username,
            display_name=data.get("name") or "",
            bio_text=bio,
            followers_count=_none_or_number(data.get("followers_count")),
            following_count=_none_or_number(data.get("follows_count")),
            posts_count=_none_or_number(data.get("media_count")),
            has_profile_pic=int(bool(data.get("profile_picture_url"))), is_private=None,
            bio_length=len(bio), has_external_url=int(bool(data.get("website"))),
        )
        result["profile_picture_url"] = data.get("profile_picture_url")
        result["website_url"] = data.get("website")
        result["profile_url"] = f"https://www.instagram.com/{connected_username}/"
        result["lookup_source_username"] = lookup_source_username
        result["lookup_method"] = lookup_method
        result["activity"] = {"status": "not_requested", "note": "Instagram screening uses profile metadata only; no posts, captions, or media were fetched."}
        return result

    def _facebook(self, username):
        token = self.credentials.get("META_ACCESS_TOKEN")
        if not token:
            raise RuntimeError("Add a Meta access token in the API Hub. Facebook lookup supports Pages, not personal profiles.")
        version = self.credentials.get("META_API_VERSION", "v21.0")
        fields = "id,name,username,followers_count,fan_count,about,description,website,picture.type(large)"
        url = f"https://graph.facebook.com/{version}/{username}"
        payload = self._request_json(url, params={"fields": fields, "access_token": token})
        picture = payload.get("picture", {}).get("data", {}).get("url") if isinstance(payload.get("picture"), dict) else None
        bio = payload.get("about") or payload.get("description") or ""
        result = _profile(
            "Facebook", payload.get("username") or payload.get("name") or username,
            display_name=payload.get("name") or "",
            bio_text=bio,
            followers_count=_none_or_number(payload.get("followers_count", payload.get("fan_count"))),
            has_profile_pic=int(bool(picture)), bio_length=len(bio), is_private=0,
            has_external_url=int(bool(payload.get("website"))),
        )
        result["activity"] = {"status": "not_available", "note": "Page post access may require extra Meta permissions."}
        if payload.get("id"):
            try:
                post_payload = self._request_json(
                    f"https://graph.facebook.com/{version}/{payload['id']}/posts",
                    params={
                        "fields": "created_time,likes.limit(0).summary(true),comments.limit(0).summary(true)",
                        "limit": 12, "access_token": token,
                    },
                )
                posts = post_payload.get("data") or []
                result["activity"] = summarize_activity([post.get("created_time") for post in posts])
            except (RuntimeError, requests.RequestException):
                pass
        return result

    def _youtube(self, username):
        key = self.credentials.get("YOUTUBE_API_KEY")
        if not key:
            raise RuntimeError("Add a YouTube Data API key in the API Hub.")
        params = {"part": "snippet,statistics,contentDetails", "key": key}
        if username.startswith("UC") and len(username) >= 20:
            params["id"] = username
        else:
            params["forHandle"] = username
        payload = self._request_json("https://www.googleapis.com/youtube/v3/channels", params=params)
        items = payload.get("items") or []
        if not items:
            raise RuntimeError("YouTube did not find a public channel for that handle or channel ID.")
        channel = items[0]
        snippet, stats = channel.get("snippet", {}), channel.get("statistics", {})
        description = snippet.get("description") or ""
        thumbs = snippet.get("thumbnails") or {}
        has_pic = bool(thumbs.get("high") or thumbs.get("medium") or thumbs.get("default"))
        result = _profile(
            "YouTube", snippet.get("customUrl", username).lstrip("@"),
            display_name=snippet.get("title") or "",
            bio_text=description,
            followers_count=_none_or_number(stats.get("subscriberCount")),
            posts_count=_none_or_number(stats.get("videoCount")),
            account_age_days=_age_days(snippet.get("publishedAt")),
            has_profile_pic=int(has_pic), bio_length=len(description),
        )
        uploads_id = (channel.get("contentDetails") or {}).get("relatedPlaylists", {}).get("uploads")
        result["activity"] = {"status": "not_available", "note": "Recent upload timing is not available."}
        if uploads_id:
            try:
                upload_payload = self._request_json(
                    "https://www.googleapis.com/youtube/v3/playlistItems",
                    params={"part": "contentDetails", "playlistId": uploads_id, "maxResults": 12, "key": key},
                )
                items = upload_payload.get("items") or []
                result["activity"] = summarize_activity([
                    (item.get("contentDetails") or {}).get("videoPublishedAt") for item in items
                ])
            except (RuntimeError, requests.RequestException):
                pass
        return result

    def _x(self, username):
        token = self.credentials.get("X_BEARER_TOKEN")
        if not token:
            raise RuntimeError("Add an X API bearer token in the API Hub. API access and rate limits depend on your X developer plan.")
        params = {"user.fields": "name,created_at,description,public_metrics,profile_image_url,verified,protected,url"}
        payload = self._request_json(
            f"https://api.x.com/2/users/by/username/{username}",
            params=params, headers={"Authorization": f"Bearer {token}"},
        )
        user = payload.get("data")
        if not user:
            raise RuntimeError("X did not return a user for that handle.")
        metrics = user.get("public_metrics") or {}
        description = user.get("description") or ""
        result = _profile(
            "X", user.get("username", username),
            display_name=user.get("name") or "",
            bio_text=description,
            followers_count=_none_or_number(metrics.get("followers_count")),
            following_count=_none_or_number(metrics.get("following_count")),
            posts_count=_none_or_number(metrics.get("tweet_count")),
            account_age_days=_age_days(user.get("created_at")),
            has_profile_pic=int(bool(user.get("profile_image_url"))),
            bio_length=len(description), has_external_url=int(bool(user.get("url"))),
            is_verified=int(bool(user.get("verified"))),
            is_private=int(bool(user.get("protected"))),
        )
        result["activity"] = {"status": "not_available", "note": "Recent post timing is not available."}
        if not user.get("protected") and user.get("id"):
            try:
                activity_payload = self._request_json(
                    f"https://api.x.com/2/users/{user['id']}/tweets",
                    params={"max_results": 10, "tweet.fields": "created_at,public_metrics", "exclude": "retweets,replies"},
                    headers={"Authorization": f"Bearer {token}"},
                )
                posts = activity_payload.get("data") or []
                # Only timestamps are retained; text and post media are ignored.
                result["activity"] = summarize_activity([post.get("created_at") for post in posts])
            except (RuntimeError, requests.RequestException):
                pass
        return result

    def _reddit(self, username):
        token = self.credentials.get("REDDIT_ACCESS_TOKEN")
        if not token:
            raise RuntimeError("Add a Reddit OAuth access token in the API Hub. Reddit API access requires OAuth and a descriptive User-Agent.")
        user_agent = self.credentials.get("REDDIT_USER_AGENT", "web:fake-social-account-detector:v1.0")
        payload = self._request_json(
            f"https://oauth.reddit.com/user/{username}/about",
            headers={"Authorization": f"Bearer {token}", "User-Agent": user_agent},
        )
        data = payload.get("data") or {}
        if not data:
            raise RuntimeError("Reddit did not return a public account for that username.")
        profile = data.get("subreddit") or {}
        description = profile.get("public_description") or profile.get("description") or ""
        icon = profile.get("icon_img") or profile.get("community_icon")
        created = data.get("created_utc")
        age = None
        if created:
            age = max(0, (datetime.now(timezone.utc).timestamp() - float(created)) / 86400)
        # Reddit does not provide comparable public follower/following totals here.
        result = _profile(
            "Reddit", data.get("name", username), account_age_days=age,
            display_name=data.get("name") or "",
            bio_text=description,
            has_profile_pic=int(bool(icon)), bio_length=len(description),
        )
        result["activity"] = {"status": "not_available", "note": "Recent post history requires additional Reddit API access."}
        try:
            submitted = self._request_json(
                f"https://oauth.reddit.com/user/{username}/submitted",
                params={"limit": 12, "raw_json": 1},
                headers={"Authorization": f"Bearer {token}", "User-Agent": user_agent},
            )
            children = ((submitted.get("data") or {}).get("children") or [])
            timestamps = [((child.get("data") or {}).get("created_utc")) for child in children]
            iso_times = [datetime.fromtimestamp(float(value), timezone.utc).isoformat() for value in timestamps if value]
            result["activity"] = summarize_activity(iso_times)
        except (RuntimeError, requests.RequestException, ValueError, OSError):
            pass
        return result


def available_profile_fields(profile: dict) -> list[str]:
    return [key for key, value in profile.items() if key != "platform" and value is not None]
