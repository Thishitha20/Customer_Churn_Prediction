
# ==========================================
# CUSTOMER CHURN PREDICTION
# Module: Data Preprocessing
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# 1. Load dataset
def load_dataset():

    file_path = "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print("Original shape:", df.shape)

    return df


# 2. Clean dataset
def clean_dataset(df):

    # Remove customer ID because it does not help predict churn
    df = df.drop(columns=["customerID"])

    # Convert TotalCharges into numeric values
    # Invalid or empty values become NaN
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    print("\nMissing values before preprocessing:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    return df


# 3. Separate features and target
def split_features_target(df):

    X = df.drop(columns=["Churn"])

    y = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return X, y


# 4. Create preprocessing pipeline
def create_preprocessor(X):

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


# 5. Split training and testing data
def prepare_data():

    df = load_dataset()

    df = clean_dataset(df)

    X, y = split_features_target(df)

    preprocessor = create_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nData preprocessing completed!")

    print("Training records:", X_train.shape[0])
    print("Testing records:", X_test.shape[0])

    print("\nTraining churn distribution:")
    print(y_train.value_counts())

    print("\nTesting churn distribution:")
    print(y_test.value_counts())

    print("\nNumerical and categorical preprocessing configured.")

    return X_train, X_test, y_train, y_test, preprocessor


# 6. Run module independently
if __name__ == "__main__":

    prepare_data()
