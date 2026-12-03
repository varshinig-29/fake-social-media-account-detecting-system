
from urllib.parse import urlparse


SUPPORTED_PLATFORMS = {
    "instagram.com": "Instagram",
    "x.com": "X",
    "twitter.com": "X",
    "facebook.com": "Facebook",
    "youtube.com": "YouTube"
}


def parse_account_identifier(value):
    value = (value or "").strip()

    if not value:
        raise ValueError("Enter a username or public profile URL.")

    # Plain username
    if (
        "://" not in value
        and "/" not in value
        and " " not in value
    ):
        return {
            "platform": "Other",
            "username": value.lstrip("@")
        }

    candidate = value if "://" in value else "https://" + value
    parsed = urlparse(candidate)

    host = parsed.netloc.lower().removeprefix("www.")

    if host not in SUPPORTED_PLATFORMS:
        raise ValueError("This platform is not supported.")

    path_parts = [
        part for part in parsed.path.split("/") if part
    ]

    if not path_parts:
        raise ValueError("The profile URL does not contain a username.")

    username = path_parts[0].lstrip("@")

    if username.lower() in {"login", "signup", "explore", "watch"}:
        raise ValueError("Enter a direct public profile URL.")

    return {
        "platform": SUPPORTED_PLATFORMS[host],
        "username": username
    }


class SocialConnectors:
    """
    Manual-input fallback.

    Official platform APIs require their own credentials,
    permissions and eligible account types.
    """

    def get_profile(self, identifier):
        parsed = parse_account_identifier(identifier)

        raise NotImplementedError(
            f"Automatic {parsed['platform']} profile retrieval "
            "is not configured. Enter public profile statistics manually."
        )
