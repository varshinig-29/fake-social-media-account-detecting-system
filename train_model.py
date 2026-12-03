
from pathlib import Path
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import MODEL_FEATURES
from generate_data import generate_dataset


def train_and_save_model(model_path):

    model_path = Path(model_path)

    # Store dataset in the project's data folder
    project_dir = model_path.parent.parent
    data_path = project_dir / "data" / "social_accounts.csv"

    data_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Load or generate dataset
    if data_path.exists():
        data = pd.read_csv(data_path)
    else:
        data = generate_dataset(
            output_path=str(data_path),
            n_samples=3000
        )

    # Check required columns
    missing_columns = [
        col for col in MODEL_FEATURES
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    if "label" not in data.columns:
        raise ValueError("Dataset must contain a label column.")

    X = data[MODEL_FEATURES]
    y = data["label"].astype(int)

    # Build machine learning pipeline
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=160,
            max_depth=10,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Train model
    model.fit(X, y)

    # Save trained model
    joblib.dump(model, model_path)

    print("Model trained and saved successfully.")

    return model


def load_or_train_model(model_path):

    model_path = Path(model_path)

    # Try loading the existing model
    if model_path.exists():

        try:
            loaded_model = joblib.load(model_path)

            # Validate the loaded object
            if (
                hasattr(loaded_model, "predict")
                and hasattr(loaded_model, "predict_proba")
                and hasattr(loaded_model, "classes_")
            ):
                print("Existing trained model loaded.")
                return loaded_model

            print("Old model is incompatible. Retraining...")

        except Exception as error:
            print("Could not load old model:", error)

        # Remove incompatible model
        model_path.unlink(missing_ok=True)

    # Train a fresh model
    return train_and_save_model(model_path)
