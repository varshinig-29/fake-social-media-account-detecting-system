
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import MODEL_FEATURES
from generate_data import generate_dataset


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "social_accounts.csv"
DEFAULT_MODEL_PATH = MODEL_DIR / "fake_detector_pipeline.pkl"

REQUIRED_COLUMNS = MODEL_FEATURES + ["label"]


# ==========================================
# DATASET VALIDATION
# ==========================================

def validate_dataset(data):

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "generate_dataset() must return a pandas DataFrame."
        )

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Generated dataset is missing columns: {missing_columns}. "
            "Please correct generate_data.py."
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    return data


# ==========================================
# LOAD OR GENERATE DATASET
# ==========================================

def get_dataset():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    data = None

    # Try loading existing dataset
    if DATA_PATH.exists():

        try:
            existing_data = pd.read_csv(DATA_PATH)

            missing = [
                col for col in REQUIRED_COLUMNS
                if col not in existing_data.columns
            ]

            if not missing and not existing_data.empty:
                data = existing_data
                print("Existing compatible dataset loaded.")

            else:
                print(
                    "Old dataset has missing columns:",
                    missing
                )

        except Exception as error:
            print("Could not read old dataset:", error)

    # Generate a fresh dataset if necessary
    if data is None:

        print("Generating a new compatible dataset...")

        # Remove old incompatible CSV
        if DATA_PATH.exists():
            DATA_PATH.unlink()

        data = generate_dataset(
            output_path=str(DATA_PATH),
            n_samples=3000
        )

        data = validate_dataset(data)

        # Save generated dataset
        data.to_csv(DATA_PATH, index=False)

        print("New dataset generated successfully.")

    return validate_dataset(data)


# ==========================================
# TRAIN MODEL
# ==========================================

def train_and_save_model(model_path=DEFAULT_MODEL_PATH):

    model_path = Path(model_path)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load valid dataset
    data = get_dataset()

    # Prepare features
    X = data[MODEL_FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Prepare target
    y = pd.to_numeric(
        data["label"],
        errors="coerce"
    )

    # Remove invalid target rows
    valid_rows = y.notna()

    X = X.loc[valid_rows]
    y = y.loc[valid_rows].astype(int)

    if X.empty:
        raise ValueError("No valid training records found.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 and 1.")

    if y.nunique() != 2:
        raise ValueError(
            "Dataset must contain both label classes: 0 and 1."
        )

    # Create model pipeline
    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=160,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    # Train
    model.fit(X, y)

    # Save
    joblib.dump(model, model_path)

    print("Model trained and saved successfully.")

    return model


# ==========================================
# MODEL VALIDATION
# ==========================================

def is_valid_model(model):

    if not callable(getattr(model, "predict", None)):
        return False

    if not callable(getattr(model, "predict_proba", None)):
        return False

    if not hasattr(model, "classes_"):
        return False

    if len(model.classes_) != 2:
        return False

    if (
        hasattr(model, "n_features_in_")
        and model.n_features_in_ != len(MODEL_FEATURES)
    ):
        return False

    return True


# ==========================================
# LOAD OR TRAIN MODEL
# ==========================================

def load_or_train_model(model_path=DEFAULT_MODEL_PATH):

    model_path = Path(model_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.exists():

        try:
            model = joblib.load(model_path)

            if is_valid_model(model):
                print("Existing compatible model loaded.")
                return model

            print("Old model is incompatible. Retraining...")

        except Exception as error:
            print("Could not load saved model:", error)

    return train_and_save_model(model_path)
