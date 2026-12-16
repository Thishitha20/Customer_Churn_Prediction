
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from data_preprocessing import prepare_data

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

import joblib


def train_decision_tree():

    print("Loading dataset...")

    X_train, X_test, y_train, y_test, preprocessor = prepare_data()

    print("\nTraining Decision Tree...")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=20,
            class_weight="balanced",
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    print("\nDecision Tree training completed!")

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_probability)

    print("\n========== DECISION TREE RESULTS ==========")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    model_path = PROJECT_ROOT / "models" / "decision_tree.pkl"

    joblib.dump(model, model_path)

    print("\nDecision Tree model saved successfully!")
    print(f"Location: {model_path}")


if __name__ == "__main__":
    train_decision_tree()
