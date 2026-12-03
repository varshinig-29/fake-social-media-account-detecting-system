
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import MODEL_FEATURES
from generate_data import generate_dataset


# Project folder paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "social_accounts.csv"
DEFAULT_MODEL_PATH = MODEL_DIR / "fake_detector_pipeline.pkl"


def train_and_save_model(model_path=DEFAULT_MODEL_PATH):
    """
    Generate/load the dataset, train the model,
    save it, and return the trained pipeline.
    """

    model_path = Path(model_path)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Load dataset or generate a new one
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
    else:
        data = generate_dataset(
            output_path=str(DATA_PATH),
            n_samples=3000
        )

    # Validate dataset columns
    required_columns = MODEL_FEATURES + ["label"]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    # Prepare input and target
    X = data[MODEL_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    y = pd.to_numeric(
        data["label"], errors="coerce"
    )

    # Remove rows with missing labels
    valid_rows = y.notna()

    X = X.loc[valid_rows]
    y = y.loc[valid_rows].astype(int)

    if len(X) == 0:
        raise ValueError("Dataset contains no valid training rows.")

    if y.nunique() < 2:
        raise ValueError(
            "Training data must contain both classes (0 and 1)."
        )

    # Create machine learning pipeline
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

    # Train model
    model.fit(X, y)

    # Save model
    joblib.dump(model, model_path)

    print(f"Model trained and saved: {model_path}")

    return model


def is_valid_model(model):
    """
    Check whether a saved model supports prediction
    and has the expected feature structure.
    """

    required_methods = [
        "predict",
        "predict_proba"
    ]

    for method in required_methods:
        if not callable(getattr(model, method, None)):
            return False

    if not hasattr(model, "classes_"):
        return False

    # Check expected classes
    if len(model.classes_) < 2:
        return False

    # Check feature count
    if hasattr(model, "n_features_in_"):
        if model.n_features_in_ != len(MODEL_FEATURES):
            return False

    return True


def load_or_train_model(model_path=DEFAULT_MODEL_PATH):
    """
    Load a compatible saved model.
    If loading fails or the model is incompatible,
    train and save a fresh model.
    """

    model_path = Path(model_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Try loading existing model
    if model_path.exists():

        try:
            loaded_model = joblib.load(model_path)

            if is_valid_model(loaded_model):
                print("Existing trained model loaded successfully.")
                return loaded_model

            print("Saved model is incompatible. Retraining...")

        except Exception as error:
            print(f"Could not load saved model: {error}")
            print("Training a new model...")

    # Train a fresh model
    return train_and_save_model(model_path)
