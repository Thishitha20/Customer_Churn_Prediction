
import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from data_preprocessing import prepare_data


def compare_models():

    print("Loading test dataset...")

    X_train, X_test, y_train, y_test, _ = prepare_data()

    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl"
    }

    results = []

    for model_name, filename in model_files.items():

        print(f"\nEvaluating {model_name}...")

        model_path = PROJECT_ROOT / "models" / filename
        model = joblib.load(model_path)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions),
            "F1 Score": f1_score(y_test, predictions),
            "ROC-AUC": roc_auc_score(y_test, probabilities)
        })

    comparison = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.round(4).to_string(index=False))

    report_path = PROJECT_ROOT / "reports" / "model_comparison.csv"

    comparison.to_csv(report_path, index=False)

    print("\nComparison report saved successfully!")
    print(f"Location: {report_path}")


if __name__ == "__main__":
    compare_models()
