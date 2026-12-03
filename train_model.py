
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import MODEL_FEATURES
from generate_data import generate_dataset


def train_and_save_model(
    model_path="models/fake_detector_pipeline.pkl"
):

    data_path = Path("data/social_accounts.csv")

    if data_path.exists():

        data = pd.read_csv(data_path)

    else:

        data = generate_dataset(data_path)

    X = data[MODEL_FEATURES]

    y = data["label"].astype(int)

    pipeline = Pipeline([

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
                random_state=42
            )
        )

    ])

    pipeline.fit(X, y)

    model_file = Path(model_path)

    model_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        pipeline,
        model_file
    )

    return pipeline


def load_or_train_model(
    model_path="models/fake_detector_pipeline.pkl"
):

    model_file = Path(model_path)

    if model_file.exists():

        try:

            return joblib.load(model_file)

        except Exception:

            model_file.unlink(missing_ok=True)

    return train_and_save_model(model_file)


if __name__ == "__main__":

    train_and_save_model()

    print("Model trained and saved successfully.")
