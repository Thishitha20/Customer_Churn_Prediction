
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Find the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the trained Random Forest pipeline
model_path = BASE_DIR / "models" / "random_forest.pkl"
model = joblib.load(model_path)

# Extract preprocessing and classifier steps
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Get the feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Get feature importance values
importance_values = classifier.feature_importances_

# Create a DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Clean feature names
importance_df["Feature"] = (
    importance_df["Feature"]
    .str.replace("num__", "", regex=False)
    .str.replace("cat__", "", regex=False)
)

# Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Save feature importance as CSV
reports_dir = BASE_DIR / "reports"
reports_dir.mkdir(exist_ok=True)

csv_path = reports_dir / "feature_importance.csv"
importance_df.to_csv(csv_path, index=False)

# Display the top 15 features
top_features = importance_df.head(15)

print("\nTOP 15 CUSTOMER CHURN FEATURES")
print(top_features.to_string(index=False))

# Create a chart
plt.figure(figsize=(12, 8))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Features Influencing Customer Churn")
plt.xlabel("Feature Importance")
plt.ylabel("Customer Features")
plt.tight_layout()

# Save chart
chart_path = reports_dir / "feature_importance.png"
plt.savefig(chart_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nFeature importance analysis completed!")
print("CSV saved at:", csv_path)
print("Chart saved at:", chart_path)
