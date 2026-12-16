
# =====================================================
# CUSTOMER CHURN PREDICTION SYSTEM
# Module: Exploratory Data Analysis (EDA)
# =====================================================

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "dataset" /
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

REPORT_PATH = BASE_DIR / "reports"

REPORT_PATH.mkdir(exist_ok=True)


# -----------------------------------------------------
# 2. LOAD DATASET
# -----------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_PATH)

    print("\nDataset loaded successfully!")
    print("Dataset shape:", df.shape)

    return df


# -----------------------------------------------------
# 3. DATASET INFORMATION
# -----------------------------------------------------

def dataset_information(df):

    print("\n========== DATASET INFORMATION ==========")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nDataset information:")
    df.info()

    print("\nStatistical summary:")
    print(df.describe())

    print("\nMissing values:")
    print(df.isnull().sum())


# -----------------------------------------------------
# 4. CUSTOMER CHURN DISTRIBUTION
# -----------------------------------------------------

def churn_distribution(df):

    churn_counts = df["Churn"].value_counts()

    plt.figure(figsize=(8, 5))

    plt.bar(
        churn_counts.index,
        churn_counts.values,
        color=["#16A34A", "#EF4444"]
    )

    plt.title("Customer Churn Distribution",
              fontsize=15)

    plt.xlabel("Customer Status")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        REPORT_PATH / "churn_distribution.png"
    )

    plt.show()


# -----------------------------------------------------
# 5. CHURN BY CONTRACT TYPE
# -----------------------------------------------------

def churn_by_contract(df):

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    contract_data.plot(
        kind="bar",
        figsize=(9, 5),
        color=["#16A34A", "#EF4444"]
    )

    plt.title("Customer Churn by Contract Type",
              fontsize=15)

    plt.xlabel("Contract Type")
    plt.ylabel("Percentage of Customers")

    plt.xticks(rotation=0)

    plt.legend(title="Churn")

    plt.tight_layout()

    plt.savefig(
        REPORT_PATH / "churn_by_contract.png"
    )

    plt.show()


# -----------------------------------------------------
# 6. CUSTOMER TENURE DISTRIBUTION
# -----------------------------------------------------

def tenure_distribution(df):

    plt.figure(figsize=(9, 5))

    for status, color in [
        ("No", "#16A34A"),
        ("Yes", "#EF4444")
    ]:

        values = df.loc[
            df["Churn"] == status,
            "tenure"
        ]

        plt.hist(
            values,
            bins=20,
            alpha=0.6,
            label=status,
            color=color
        )

    plt.title("Customer Tenure Distribution",
              fontsize=15)

    plt.xlabel("Tenure (Months)")
    plt.ylabel("Number of Customers")

    plt.legend(title="Churn")

    plt.tight_layout()

    plt.savefig(
        REPORT_PATH / "tenure_distribution.png"
    )

    plt.show()


# -----------------------------------------------------
# 7. MONTHLY CHARGES ANALYSIS
# -----------------------------------------------------

def monthly_charges_analysis(df):

    monthly_data = [
        df.loc[
            df["Churn"] == "No",
            "MonthlyCharges"
        ],

        df.loc[
            df["Churn"] == "Yes",
            "MonthlyCharges"
        ]
    ]

    plt.figure(figsize=(8, 5))

    plt.boxplot(
        monthly_data,
        tick_labels=["Retained", "Churned"]
    )

    plt.title("Monthly Charges vs Customer Churn",
              fontsize=15)

    plt.xlabel("Customer Status")
    plt.ylabel("Monthly Charges")

    plt.tight_layout()

    plt.savefig(
        REPORT_PATH / "monthly_charges_by_churn.png"
    )

    plt.show()


# -----------------------------------------------------
# 8. CHURN STATISTICS
# -----------------------------------------------------

def churn_statistics(df):

    print("\n========== CHURN STATISTICS ==========")

    print("\nCustomer churn percentages:")

    print(
        df["Churn"].value_counts(normalize=True) * 100
    )

    print("\nAverage monthly charges:")

    print(
        df.groupby("Churn")["MonthlyCharges"].mean()
    )

    print("\nAverage customer tenure:")

    print(
        df.groupby("Churn")["tenure"].mean()
    )


# -----------------------------------------------------
# 9. MAIN FUNCTION
# -----------------------------------------------------

def main():

    df = load_data()

    dataset_information(df)

    churn_distribution(df)

    churn_by_contract(df)

    tenure_distribution(df)

    monthly_charges_analysis(df)

    churn_statistics(df)

    print("\n====================================")
    print("EDA COMPLETED SUCCESSFULLY!")
    print("Charts saved inside reports folder.")
    print("====================================")


# -----------------------------------------------------
# 10. EXECUTION
# -----------------------------------------------------

if __name__ == "__main__":

    main()
