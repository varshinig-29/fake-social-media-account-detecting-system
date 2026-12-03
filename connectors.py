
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
        raise ValueError(
            "Enter a username or public profile URL."
        )

    candidate = (
        value
        if "://" in value
        else "https://" + value
    )

    parsed = urlparse(candidate)

    host = (
        parsed.netloc
        .lower()
        .removeprefix("www.")
    )

    path_parts = [
        part
        for part in parsed.path.split("/")
        if part
    ]

    if host in SUPPORTED_PLATFORMS and path_parts:

        return {
            "platform": SUPPORTED_PLATFORMS[host],
            "username": path_parts[0].lstrip("@")
        }

    if (
        "://" not in value
        and "/" not in value
        and " " not in value
    ):

        return {
            "platform": "Other",
            "username": value.lstrip("@")
        }

    raise ValueError(
        "Could not recognize this profile URL."
    )


class SocialConnectors:

    def get_profile(self, identifier):

        raise NotImplementedError(
            "Automatic profile fetching is not enabled. "
            "Enter public profile statistics manually."
        )
