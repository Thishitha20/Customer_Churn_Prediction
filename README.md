# Customer Churn Prediction System

A machine learning-based web application that analyzes customer information and predicts whether a customer is likely to leave a service.

The system provides churn probability, risk classification, customer retention recommendations, analytics, and prediction history through an interactive Flask dashboard.

## Project Overview

Customer churn is an important challenge for subscription-based businesses. This project uses machine learning algorithms to identify customers who may discontinue a service.

The application allows users to enter customer details, generate churn predictions, understand risk levels, and explore customer analytics.

## Key Features

- Customer churn prediction using machine learning.
- Three trained models: Logistic Regression, Decision Tree, and Random Forest.
- Model performance comparison.
- Customer churn analytics dashboard.
- Feature importance visualization.
- Low, Medium, and High churn risk classification.
- Customer retention recommendations.
- Prediction history stored using SQLite.
- Search and filter prediction records.
- Delete prediction history records.
- Download prediction reports as CSV.
- Responsive web interface.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Model Storage | Joblib |

## Machine Learning Models

The project trains and evaluates three classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest

### Model Performance

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 73.81% | 84.13% |
| Decision Tree | 74.02% | 82.87% |
| Random Forest | 75.66% | 83.77% |

Random Forest achieved the highest accuracy among the three evaluated models.

## Dataset

- Dataset: IBM Telco Customer Churn
- Total records: 7,043
- Total columns: 21
- Target variable: Churn
- Training and testing split: 80:20

## Project Structure

```text
Customer_Churn_Prediction/
│
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── decision_tree.pkl
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
├── reports/
│   ├── churn_by_contract.png
│   ├── churn_distribution.png
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── model_comparison.csv
│   ├── monthly_charges_by_churn.png
│   └── tenure_distribution.png
│
├── src/
│   ├── app.py
│   ├── data_preprocessing.py
│   ├── database.py
│   ├── decision_tree_training.py
│   ├── exploratory_data_analysis.py
│   ├── feature_importance.py
│   ├── model_comparison.py
│   ├── model_training.py
│   └── random_forest_training.py
│
├── static/
│   ├── css/
│   ├── images/
│   └── js/
│
├── templates/
│   ├── history.html
│   └── index.html
│
├── .gitignore
├── README.md
└── requirements.txt
```

The SQLite database is created locally by the application and is not included in the repository.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Thishitha20/Customer_Churn_Prediction.git
```

### 2. Open the project folder

```bash
cd Customer_Churn_Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask application

```bash
python src/app.py
```

### 5. Open in your browser

```text
http://127.0.0.1:5000
```

## How to Use

1. Open the application in your browser.
2. Enter the customer's information.
3. Submit the details to generate a churn prediction.
4. View the predicted churn probability and risk category.
5. Explore customer analytics and feature importance.
6. View, search, filter, or delete prediction history.
7. Download prediction reports as CSV files.

## Future Enhancements

- Deploy the application online.
- Improve prediction performance through hyperparameter tuning.
- Add more customer analytics.
- Explore additional machine learning algorithms.

## Project Status

Completed: machine learning model training, model comparison, Flask dashboard, churn prediction, customer analytics, retention recommendations, and prediction history.

## Author

**Thishitha M.**

GitHub: [Thishitha20](https://github.com/Thishitha20)