"""Generate a clearly labeled synthetic account dataset for classroom use."""

from pathlib import Path

import numpy as np
import pandas as pd


PLATFORMS = ["Instagram", "X", "Facebook", "LinkedIn", "TikTok", "YouTube", "Reddit"]
COLUMNS = [
    "platform",
    "username",
    "display_name",
    "bio_text",
    "username_digits_ratio",
    "followers_count",
    "following_count",
    "posts_count",
    "account_age_days",
    "has_profile_pic",
    "bio_length",
    "has_external_url",
    "is_verified",
    "is_private",
    "is_fake",
]


def _group(rng, count, label, **columns):
    result = {name: np.asarray(values) for name, values in columns.items()}
    result["is_fake"] = np.full(count, label, dtype=np.int8)
    return pd.DataFrame(result)


def generate_dataset(n_samples=2000, save_path="data/social_accounts.csv", random_state=42):
    """Create 35% established real, 15% new legitimate, and 50% fake records.

    The generated labels are synthetic rules for pipeline demonstrations. They
    are not ground-truth evidence about real social-media accounts.
    """
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20 to represent all three groups.")

    rng = np.random.default_rng(random_state)
    established_count = int(round(n_samples * 0.35))
    new_count = int(round(n_samples * 0.15))
    fake_count = n_samples - established_count - new_count

    established_followers = np.exp(
        rng.uniform(np.log(150), np.log(50_000), established_count)
    ).astype(int)
    established_names = rng.choice(
        ["Aarav Mehta", "Maya Sharma", "Ananya Rao", "Rohan Patel", "Priya Nair",
         "Kabir Singh", "Isha Kapoor", "Dev Malhotra", "Meera Joshi", "Arjun Kumar",
         "Nina Thomas", "Sam Lee", "Alex Morgan", "Jordan Taylor", "Taylor Reed"],
        established_count,
    )
    established_bios = rng.choice(
        ["Photography, travel and little moments.", "Student | music, books and good coffee.",
         "Designer sharing projects and everyday life.", "Runner, reader, always learning.",
         "Food, family and weekend adventures.", "Building things and learning along the way.",
         "Artist • maker • based in the city.", "Here for friends, photos and new ideas.", ""],
        established_count,
        p=[.14, .14, .12, .12, .12, .12, .10, .10, .04],
    )
    established_usernames = rng.choice(
        ["aarav.mehta", "maya_sharma", "ananya.rao", "rohanpatel", "priya.nair",
         "kabir_singh", "ishakapoor", "dev.malhotra", "meera_joshi", "arjunkumar",
         "nina.thomas", "samlee", "alex.photography", "jordan.taylor", "taylorreed"],
        established_count,
    )
    established = _group(
        rng,
        established_count,
        0,
        platform=rng.choice(PLATFORMS, established_count),
        username=established_usernames,
        display_name=established_names,
        bio_text=established_bios,
        username_digits_ratio=rng.uniform(0.0, 0.15, established_count),
        followers_count=established_followers,
        following_count=rng.integers(100, 1_201, established_count),
        posts_count=rng.integers(10, 1_201, established_count),
        account_age_days=rng.integers(180, 3_001, established_count),
        has_profile_pic=rng.binomial(1, 0.96, established_count),
        bio_length=np.array([len(text) for text in established_bios]),
        has_external_url=rng.binomial(1, 0.30, established_count),
        is_verified=rng.binomial(1, 0.04, established_count),
        is_private=rng.binomial(1, 0.12, established_count),
    )

    new_names = rng.choice(
        ["Rahul", "Sana Khan", "Kavya", "Aditya Rao", "Riya", "Aman Verma",
         "Anu Thomas", "Noah Kim", "Mila Rose", "Chris Jordan", "Leah Patel"],
        new_count,
    )
    new_bios = rng.choice(
        ["New here, sharing a little about me.", "Friends, music and daily life.",
         "Starting fresh. Say hello!", "Student | books and travel.",
         "Just me, my family and my hobbies.", "", "New account for friends."],
        new_count,
        p=[.20, .19, .16, .15, .13, .08, .09],
    )
    new_usernames = rng.choice(
        ["rahul.mehta", "sana_khan", "kavya.rao", "aditya_r", "riya.nair",
         "amanverma", "anu.thomas", "noahkim", "mila.rose", "chrisjordan", "leahpatel"],
        new_count,
    )
    new_users = _group(
        rng,
        new_count,
        0,
        platform=rng.choice(PLATFORMS, new_count),
        username=new_usernames,
        display_name=new_names,
        bio_text=new_bios,
        username_digits_ratio=rng.uniform(0.0, 0.15, new_count),
        followers_count=rng.integers(5, 121, new_count),
        following_count=rng.integers(15, 151, new_count),
        posts_count=rng.integers(0, 13, new_count),
        account_age_days=rng.integers(1, 15, new_count),
        has_profile_pic=rng.binomial(1, 0.90, new_count),
        bio_length=np.array([len(text) for text in new_bios]),
        has_external_url=rng.binomial(1, 0.10, new_count),
        is_verified=np.zeros(new_count, dtype=np.int8),
        is_private=rng.binomial(1, 0.45, new_count),
    )

    fake_names = rng.choice(
        ["Crypto Airdrop 99482", "Official Support 24", "Free Reward 777",
         "Claim Bonus 482", "Trading Signals 900", "Backup Account 55",
         "Giveaway Winner 2026", "Promo Deals 88", "Fast Profit 710", "Support Team 24"],
        fake_count,
    )
    fake_bios = rng.choice(
        ["DM for free coins", "Claim your bonus now", "Official giveaway 24/7",
         "Free rewards today", "Crypto signals DM", "", "Support account"],
        fake_count,
        p=[.20, .18, .16, .14, .13, .12, .07],
    )
    fake_usernames = rng.choice(
        ["crypto_airdrop_99482", "official_support_24", "free_reward_777",
         "claim_bonus_482", "trading_signals_900", "backup_account_55",
         "giveaway_winner_2026", "promo_deals_88", "fast_profit_710", "support_team_24"],
        fake_count,
    )
    fake_accounts = _group(
        rng,
        fake_count,
        1,
        platform=rng.choice(PLATFORMS, fake_count),
        username=fake_usernames,
        display_name=fake_names,
        bio_text=fake_bios,
        username_digits_ratio=rng.uniform(0.25, 0.75, fake_count),
        followers_count=rng.integers(0, 151, fake_count),
        following_count=rng.integers(800, 5_001, fake_count),
        posts_count=rng.integers(30, 601, fake_count),
        account_age_days=rng.integers(1, 31, fake_count),
        has_profile_pic=rng.binomial(1, 0.35, fake_count),
        bio_length=np.array([len(text) for text in fake_bios]),
        has_external_url=rng.binomial(1, 0.40, fake_count),
        is_verified=np.zeros(fake_count, dtype=np.int8),
        is_private=rng.binomial(1, 0.05, fake_count),
    )

    dataset = pd.concat([established, new_users, fake_accounts], ignore_index=True)
    dataset = dataset[COLUMNS].sample(frac=1, random_state=random_state).reset_index(drop=True)
    dataset["username_digits_ratio"] = dataset["username_digits_ratio"].round(4)

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    return dataset


if __name__ == "__main__":
    generated = generate_dataset()
    print(f"Generated {len(generated):,} synthetic account rows at data/social_accounts.csv")
    print(generated["is_fake"].value_counts().sort_index().rename(index={0: "real-labeled", 1: "fake-labeled"}))
