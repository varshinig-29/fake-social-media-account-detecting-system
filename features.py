"""Shared account-only feature engineering for training and app inference."""

import math


FEATURE_NAMES = [
    "log_followers",
    "log_following",
    "log_media_count",
    "log_bio_length",
    "log_follower_following_ratio",
    "username_length",
    "username_digit_ratio",
    "has_profile_picture",
    "is_private",
]

FEATURE_LABELS = {
    "log_followers": "Follower count",
    "log_following": "Following count",
    "log_media_count": "Media count",
    "log_bio_length": "Bio length",
    "log_follower_following_ratio": "Follower/following balance",
    "username_length": "Username length",
    "username_digit_ratio": "Username digit share",
    "has_profile_picture": "Profile picture",
    "is_private": "Private-account setting",
}


def engineer_profile(profile):
    """Return model features from the same eight visible profile fields."""
    followers = max(float(profile["userFollowerCount"]), 0.0)
    following = max(float(profile["userFollowingCount"]), 0.0)
    media_count = max(float(profile["userMediaCount"]), 0.0)
    bio_length = max(float(profile["userBiographyLength"]), 0.0)
    username_length = max(float(profile["usernameLength"]), 1.0)
    digit_count = max(float(profile["usernameDigitCount"]), 0.0)

    return {
        "log_followers": math.log1p(followers),
        "log_following": math.log1p(following),
        "log_media_count": math.log1p(media_count),
        "log_bio_length": math.log1p(bio_length),
        "log_follower_following_ratio": math.log((followers + 1.0) / (following + 1.0)),
        "username_length": username_length,
        "username_digit_ratio": digit_count / username_length,
        "has_profile_picture": float(profile["userHasProfilPic"]),
        "is_private": float(profile["userIsPrivate"]),
    }


def feature_vector(profile):
    engineered = engineer_profile(profile)
    return [engineered[name] for name in FEATURE_NAMES]
