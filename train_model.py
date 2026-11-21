"""Train the classroom fake-account screening pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from generate_data import COLUMNS, generate_dataset


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "social_accounts.csv"
MODEL_PATH = ROOT / "models" / "fake_detector_pipeline.pkl"
LABEL_COLUMN = "is_fake"
MODEL_FEATURES = [column for column in COLUMNS if column not in {LABEL_COLUMN, "is_private"}]
FLAG_FEATURES = ["has_profile_pic", "has_external_url", "is_verified"]
NUMERIC_FEATURES = [column for column in MODEL_FEATURES if column not in {
    "platform", "username", "display_name", "bio_text", *FLAG_FEATURES
}] + [
    "follower_following_ratio",
    "posts_per_day",
    "engagement_proxy",
    "display_name_length",
    "name_digits_ratio",
    "bio_spam_keyword_count",
]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add stable ratio features while preserving missing values."""
    result = frame.copy()
    for column in MODEL_FEATURES:
        if column not in result:
            result[column] = "" if column in {"username", "display_name", "bio_text"} else ("Unknown" if column == "platform" else np.nan)

    for column in ("username", "display_name", "bio_text"):
        result[column] = result[column].fillna("").astype(str)

    followers = pd.to_numeric(result["followers_count"], errors="coerce")
    following = pd.to_numeric(result["following_count"], errors="coerce")
    posts = pd.to_numeric(result["posts_count"], errors="coerce")
    age = pd.to_numeric(result["account_age_days"], errors="coerce")
    result["follower_following_ratio"] = followers / (following + 1)
    result["posts_per_day"] = posts / (age + 1)
    result["engagement_proxy"] = followers / (posts + 1)
    result["display_name_length"] = result["display_name"].str.len()
    name_chars = result["display_name"].str.replace(r"[^A-Za-z0-9]", "", regex=True)
    name_digits = name_chars.str.count(r"[0-9]")
    result["name_digits_ratio"] = name_digits / name_chars.str.len().replace(0, np.nan)
    suspicious_bio_terms = r"\b(airdrop|giveaway|claim|bonus|free|crypto|profit|signals|dm|whatsapp|telegram|investment)\b"
    result["bio_spam_keyword_count"] = result["bio_text"].str.lower().str.count(suspicious_bio_terms)
    result["name_handle_text"] = (result["username"] + " " + result["display_name"]).str.strip()
    result["platform"] = result["platform"].fillna("Unknown").astype(str)
    return result[MODEL_FEATURES + NUMERIC_FEATURES[-6:] + ["name_handle_text"]]


def build_pipeline() -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    binary = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("binary", binary, FLAG_FEATURES),
            ("platform", categorical, ["platform"]),
            ("name_and_handle", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=500, min_df=2), "name_handle_text"),
            ("bio_words", TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2), max_features=500, min_df=2, sublinear_tf=True), "bio_text"),
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def train_and_save_model(data_path: Path | str = DATA_PATH, model_path: Path | str = MODEL_PATH) -> dict:
    data_path = Path(data_path)
    model_path = Path(model_path)
    if not data_path.exists():
        generate_dataset(save_path=str(data_path))

    data = pd.read_csv(data_path)
    if LABEL_COLUMN not in data or data[LABEL_COLUMN].nunique() != 2:
        raise ValueError("Training CSV must contain both is_fake=0 and is_fake=1 rows.")
    X = engineer_features(data)
    y = data[LABEL_COLUMN].astype(int)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    validation_pipeline = build_pipeline()
    validation_pipeline.fit(X_train, y_train)
    predictions = validation_pipeline.predict(X_valid)
    fake_probability = validation_pipeline.predict_proba(X_valid)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_valid, predictions)),
        "precision": float(precision_score(y_valid, predictions, zero_division=0)),
        "recall": float(recall_score(y_valid, predictions, zero_division=0)),
        "f1": float(f1_score(y_valid, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_valid, fake_probability)),
        "validation_rows": int(len(y_valid)),
        "data_kind": "synthetic",
    }

    deploy_pipeline = build_pipeline()
    deploy_pipeline.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": deploy_pipeline,
            "accuracy": metrics["accuracy"],
            "roc_auc": metrics["roc_auc"],
            "metrics": metrics,
            "data_kind": "synthetic",
            "training_rows": int(len(data)),
            "feature_columns": MODEL_FEATURES,
        },
        model_path,
    )
    print(f"Trained on {len(data):,} synthetic account profiles; held-out rows: {len(y_valid):,}")
    print("Synthetic holdout metrics:", metrics)
    print(f"Saved model: {model_path}")
    return metrics


train_model = train_and_save_model


if __name__ == "__main__":
    train_and_save_model()
