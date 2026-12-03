
from pathlib import Path

import numpy as np
import pandas as pd

from features import MODEL_FEATURES


def generate_dataset(output_path=None, n_samples=3000):
    """
    Generate synthetic social media account data
    for the SocialShield machine-learning model.

    Label:
        0 = Likely genuine
        1 = Potentially suspicious
    """

    if n_samples < 100:
        raise ValueError("Generate at least 100 samples.")

    rng = np.random.default_rng(42)

    # ---------------------------------------
    # Generate basic account information
    # ---------------------------------------

    followers = rng.integers(0, 50000, n_samples)

    following = rng.integers(0, 10000, n_samples)

    posts = rng.integers(0, 3000, n_samples)

    account_age_days = rng.integers(1, 5000, n_samples)

    bio_length = rng.integers(0, 250, n_samples)

    username_digit_ratio = rng.uniform(0, 0.8, n_samples)

    username_has_many_digits = (
        username_digit_ratio > 0.35
    ).astype(int)

    has_profile_pic = rng.choice(
        [0, 1],
        size=n_samples,
        p=[0.15, 0.85]
    )

    is_verified = rng.choice(
        [0, 1],
        size=n_samples,
        p=[0.95, 0.05]
    )

    # ---------------------------------------
    # Calculate derived features
    # ---------------------------------------

    follower_following_ratio = (
        followers / np.maximum(following, 1)
    )

    posts_per_day = (
        posts / np.maximum(account_age_days, 1)
    )

    # ---------------------------------------
    # Create synthetic suspiciousness score
    # ---------------------------------------

    score = np.zeros(n_samples, dtype=float)

    score += (account_age_days < 90) * 1.2

    score += (followers < 30) * 0.8

    score += (following > 1500) * 0.8

    score += (follower_following_ratio < 0.1) * 0.7

    score += (username_has_many_digits == 1) * 0.7

    score += (has_profile_pic == 0) * 0.8

    score += (bio_length < 10) * 0.4

    score += (posts == 0) * 0.5

    score += (posts_per_day > 10) * 0.4

    score -= (is_verified == 1) * 1.0

    # Add variation so the generated labels
    # are not perfectly determined by one rule.
    score += rng.normal(0, 0.65, n_samples)

    # ---------------------------------------
    # Generate binary labels
    # ---------------------------------------

    label = (score >= 1.8).astype(int)

    # Ensure both classes exist.
    if len(np.unique(label)) < 2:
        order = np.argsort(score)
        label[order[:n_samples // 2]] = 0
        label[order[n_samples // 2:]] = 1

    # ---------------------------------------
    # Create DataFrame
    # ---------------------------------------

    data = pd.DataFrame({
        "followers": followers,
        "following": following,
        "posts": posts,
        "account_age_days": account_age_days,
        "follower_following_ratio": follower_following_ratio,
        "posts_per_day": posts_per_day,
        "bio_length": bio_length,
        "username_digit_ratio": username_digit_ratio,
        "username_has_many_digits": username_has_many_digits,
        "has_profile_pic": has_profile_pic,
        "is_verified": is_verified,
        "label": label
    })

    # Maintain the exact feature order.
    data = data[MODEL_FEATURES + ["label"]]

    # ---------------------------------------
    # Save CSV if output path is provided
    # ---------------------------------------

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data.to_csv(output_path, index=False)

        print(f"Dataset saved to: {output_path}")

    print("Dataset generated successfully.")
    print("Total records:", len(data))
    print("Genuine samples:", int((data["label"] == 0).sum()))
    print("Suspicious samples:", int((data["label"] == 1).sum()))

    return data
