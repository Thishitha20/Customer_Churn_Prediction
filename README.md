# Customer Churn Prediction System

## Project Overview

A machine learning-based web application that analyzes
customer information and predicts the possibility of
customer churn.

The system provides churn probability, risk classification,
retention recommendations, and prediction history.

## Features

- Customer churn prediction
- Logistic Regression, Decision Tree, and Random Forest
- Model performance comparison
- Customer analytics dashboard
- Feature importance visualization
- Low, Medium, and High risk classification
- Retention recommendations
- Prediction history using SQLite
- Search and filter prediction records
- CSV prediction report download
- Responsive web interface

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- HTML
- CSS
- JavaScript
- SQLite

## Model Performance

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 73.81% | 84.13% |
| Decision Tree | 74.02% | 82.87% |
| Random Forest | 75.66% | 83.77% |

## Project Structure

- dataset/ - Customer dataset
- src/ - Python source code
- models/ - Trained machine learning models
- reports/ - Analysis reports and charts
- database/ - SQLite database
- templates/ - HTML templates
- static/ - CSS, JavaScript, and images

## How to Run

1. Activate the Python environment.
2. Install the required libraries.
3. Run the Flask application:

   python src/app.py

4. Open http://127.0.0.1:5000 in your browser.

## Dataset

IBM Telco Customer Churn dataset.

## Project Status

Completed core machine learning, Flask application,
prediction history, and responsive dashboard features.