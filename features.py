
import re


# ==================================================
# MODEL FEATURES
# ==================================================

MODEL_FEATURES = [
    "followers",
    "following",
    "posts",
    "account_age_days",
    "follower_following_ratio",
    "posts_per_day",
    "bio_length",
    "username_digit_ratio",
    "username_has_many_digits",
    "has_profile_pic",
    "is_verified"
]


# ==================================================
# SAFE INTEGER CONVERSION
# ==================================================

def safe_int(value, default=0):

    try:
        number = int(value or 0)

        return max(0, number)

    except (ValueError, TypeError, OverflowError):

        return default


# ==================================================
# FEATURE ENGINEERING
# ==================================================

def build_features(profile):

    if not isinstance(profile, dict):
        raise TypeError(
            "Profile input must be a dictionary."
        )

    # Basic profile information
    username = str(
        profile.get("username", "") or ""
    ).strip()

    bio = str(
        profile.get("bio", "") or ""
    ).strip()

    # Convert numerical inputs safely
    followers = safe_int(
        profile.get("followers", 0)
    )

    following = safe_int(
        profile.get("following", 0)
    )

    posts = safe_int(
        profile.get("posts", 0)
    )

    account_age_days = safe_int(
        profile.get("account_age_days", 0)
    )

    # Username analysis
    digit_count = sum(
        character.isdigit()
        for character in username
    )

    username_length = max(
        len(username),
        1
    )

    username_digit_ratio = (
        digit_count / username_length
    )

    username_has_many_digits = int(
        bool(re.search(r"\d{4,}", username))
    )

    # Profile completeness
    has_profile_pic = int(
        bool(profile.get("has_profile_pic", 0))
    )

    is_verified = int(
        bool(profile.get("is_verified", 0))
    )

    # Calculate derived features
    follower_following_ratio = (
        followers / (following + 1)
    )

    posts_per_day = (
        posts / (account_age_days + 1)
    )

    bio_length = len(bio)

    # Return features in model-compatible format
    features = {

        "followers": followers,

        "following": following,

        "posts": posts,

        "account_age_days": account_age_days,

        "follower_following_ratio":
            follower_following_ratio,

        "posts_per_day":
            posts_per_day,

        "bio_length":
            bio_length,

        "username_digit_ratio":
            username_digit_ratio,

        "username_has_many_digits":
            username_has_many_digits,

        "has_profile_pic":
            has_profile_pic,

        "is_verified":
            is_verified
    }

    # Validate feature availability
    missing_features = [
        feature
        for feature in MODEL_FEATURES
        if feature not in features
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    return features
