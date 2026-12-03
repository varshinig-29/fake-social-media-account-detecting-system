
from pathlib import Path
import numpy as np
import pandas as pd


def generate_dataset(
    output_path="data/social_accounts.csv",
    n_samples=3000,
    random_state=42
):

    rng = np.random.default_rng(random_state)

    rows = []

    for _ in range(n_samples):

        label = int(rng.random() < 0.45)

        if label == 1:

            followers = int(rng.lognormal(3.5, 1.2))
            following = int(rng.lognormal(5.0, 1.0))
            posts = int(rng.lognormal(2.0, 1.0))
            age = int(rng.integers(5, 900))

            bio_length = int(rng.integers(0, 45))
            digit_ratio = float(rng.uniform(0.15, 0.65))

            many_digits = int(rng.random() < 0.55)
            profile_pic = int(rng.random() < 0.45)

            verified = 0

        else:

            followers = int(rng.lognormal(5.5, 1.4))
            following = int(rng.lognormal(4.2, 1.1))
            posts = int(rng.lognormal(3.0, 1.1))
            age = int(rng.integers(180, 5000))

            bio_length = int(rng.integers(15, 160))
            digit_ratio = float(rng.uniform(0.0, 0.25))

            many_digits = int(rng.random() < 0.08)
            profile_pic = int(rng.random() < 0.9)

            verified = int(rng.random() < 0.06)

        rows.append({

            "followers": followers,

            "following": following,

            "posts": posts,

            "account_age_days": age,

            "follower_following_ratio":
                followers / (following + 1),

            "posts_per_day":
                posts / (age + 1),

            "bio_length": bio_length,

            "username_digit_ratio": digit_ratio,

            "username_has_many_digits": many_digits,

            "has_profile_pic": profile_pic,

            "is_verified": verified,

            "label": label
        })

    df = pd.DataFrame(rows)

    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(path, index=False)

    return df


if __name__ == "__main__":

    dataset = generate_dataset()

    print(
        f"Created {len(dataset)} synthetic rows."
    )
