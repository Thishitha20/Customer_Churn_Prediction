
import sys
from pathlib import Path

# Find the main project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Import our existing preprocessing function
sys.path.append(str(PROJECT_ROOT / "src"))

from data_preprocessing import prepare_data

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

import joblib


def train_logistic_regression():

    print("Loading and preprocessing dataset...")

    X_train, X_test, y_train, y_test, preprocessor = (
        prepare_data()
    )

    print("\nTraining Logistic Regression model...")

    # Create model pipeline
    from sklearn.pipeline import Pipeline

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Train the model
    model.fit(X_train, y_train)

    print("\nModel training completed!")

    # Predict test data
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_probability)

    print("\n========== MODEL EVALUATION ==========")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save trained model
    model_path = PROJECT_ROOT / "models" / "logistic_regression.pkl"

    joblib.dump(model, model_path)

    print("\nModel saved successfully!")
    print(f"Location: {model_path}")


if __name__ == "__main__":
    train_logistic_regression()
