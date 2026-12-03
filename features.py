
import re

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


def build_features(profile):

    username = str(profile.get("username", "") or "")

    followers = max(
        0, int(profile.get("followers", 0) or 0)
    )

    following = max(
        0, int(profile.get("following", 0) or 0)
    )

    posts = max(
        0, int(profile.get("posts", 0) or 0)
    )

    age = max(
        0, int(profile.get("account_age_days", 0) or 0)
    )

    bio = str(profile.get("bio", "") or "")

    digits = sum(
        ch.isdigit() for ch in username
    )

    length = max(len(username), 1)

    return {

        "followers": followers,

        "following": following,

        "posts": posts,

        "account_age_days": age,

        "follower_following_ratio":
            followers / (following + 1),

        "posts_per_day":
            posts / (age + 1),

        "bio_length":
            len(bio),

        "username_digit_ratio":
            digits / length,

        "username_has_many_digits":
            int(bool(re.search(r"\d{4,}", username))),

        "has_profile_pic":
            int(bool(profile.get("has_profile_pic", 0))),

        "is_verified":
            int(bool(profile.get("is_verified", 0)))
    }
