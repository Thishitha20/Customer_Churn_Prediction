
from flask import Flask, request, jsonify, render_template, Response
import joblib
import pandas as pd
from pathlib import Path
import json
from database import create_table, get_connection

# Create Flask application
app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
    )

# Find the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the trained Random Forest pipeline
MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
model = joblib.load(MODEL_PATH)
# Initialize prediction history database
create_table()

# Customer input columns used during model training
FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]
# Validate customer input received from the frontend
def validate_customer_data(customer_data):

    if not isinstance(customer_data, dict):
        raise ValueError("Customer data must be a JSON object.")

    # Check missing fields
    missing_fields = [
        column for column in FEATURE_COLUMNS
        if column not in customer_data
    ]

    if missing_fields:
        raise ValueError(
            "Missing required fields: " + ", ".join(missing_fields)
        )

    # Check empty fields
    for column in FEATURE_COLUMNS:
        value = customer_data[column]

        if value is None or str(value).strip() == "":
            raise ValueError(f"{column} cannot be empty.")

    # Allowed dropdown values
    allowed_values = {
        "gender": ["Female", "Male"],
        "SeniorCitizen": ["0", "1"],
        "Partner": ["Yes", "No"],
        "Dependents": ["Yes", "No"],
        "PhoneService": ["Yes", "No"],
        "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "Yes", "No internet service"],
        "StreamingTV": ["Yes", "No", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    }

    # Validate dropdown selections
    for column, options in allowed_values.items():

        if str(customer_data[column]).strip() not in options:
            raise ValueError(f"Invalid selection for {column}.")

    # Validate numeric fields
    numeric_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numeric_columns:

        try:
            value = float(customer_data[column])
        except (ValueError, TypeError):
            raise ValueError(f"{column} must contain a valid number.")

        if not pd.notna(value) or value in (float("inf"), float("-inf")):
            raise ValueError(f"{column} must contain a finite number.")

        if value < 0:
            raise ValueError(f"{column} cannot be negative.")

    # Tenure must be a whole number between 0 and 100
    tenure = float(customer_data["tenure"])

    if not tenure.is_integer() or tenure > 100:
        raise ValueError("Tenure must be a whole number between 0 and 100.")

    return True

# Home route
@app.route("/")
def home():
    return render_template("index.html")
    
@app.route("/history")
def history():
    connection = get_connection()

    try:
        records = connection.execute("""
            SELECT id, prediction_date, prediction,
                   churn_probability, risk_level
            FROM prediction_history
            ORDER BY id DESC
        """).fetchall()
        
        total_predictions = len(records)

        churn_predictions = sum(
            1 for record in records
            if record["prediction"] == "Churn"
        )

        high_risk_customers = sum(
            1 for record in records
            if record["risk_level"] == "High"
        )


    finally:
        connection.close()

    return render_template(
        "history.html",
        records=records,
        total_predictions=total_predictions,
        churn_predictions=churn_predictions,
        high_risk_customers=high_risk_customers
    )
   

# Delete an individual prediction from history
@app.route("/delete-history/<int:record_id>", methods=["POST"])
def delete_history(record_id):

    connection = get_connection()

    try:
        cursor = connection.execute(
            "DELETE FROM prediction_history WHERE id = ?",
            (record_id,)
        )

        connection.commit()

        if cursor.rowcount == 0:
            return jsonify({
                "success": False,
                "message": "Prediction record not found."
            }), 404

        return jsonify({
            "success": True,
            "message": "Prediction deleted successfully."
        })

    finally:
        connection.close()

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Receive customer information
        customer_data = request.get_json(silent=True)

        if not customer_data:
            return jsonify({
                "error": "Please provide customer data in JSON format."
            }), 400

                # Validate all customer input
        validate_customer_data(customer_data)

        # Convert input into a DataFrame
        input_data = pd.DataFrame(
            [[customer_data[column] for column in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS
        )

        # Convert numeric columns
        numeric_columns = [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        for column in numeric_columns:
            input_data[column] = pd.to_numeric(
                input_data[column],
                errors="raise"
            )

        # Generate prediction
        prediction = int(model.predict(input_data)[0])

        # Calculate churn probability
        probability = float(model.predict_proba(input_data)[0][1])

        # Convert probability into percentage
        churn_percentage = round(probability * 100, 2)

        # Determine risk category for display
        if churn_percentage < 30:
            risk_level = "Low"
        elif churn_percentage < 60:
            risk_level = "Medium"
        else:
            risk_level = "High"

        # Prepare response
        result = {
            "prediction": "Churn" if prediction == 1 else "No Churn",
            "churn_probability": churn_percentage,
            "risk_level": risk_level
        }

        # Save prediction to SQLite database
        connection = get_connection()

        try:
            connection.execute("""
                INSERT INTO prediction_history
                (prediction, churn_probability, risk_level, customer_data)
                VALUES (?, ?, ?, ?)
            """, (
                result["prediction"],
                result["churn_probability"],
                result["risk_level"],
                json.dumps(customer_data)
            ))

            connection.commit()
            print("SUCCESS: Prediction saved to SQLite database!")

        finally:
            connection.close()

        return jsonify(result)


    except (ValueError, TypeError) as error:
        return jsonify({
            "error": f"Invalid customer input: {str(error)}"
        }), 400

    except Exception as error:
        return jsonify({
            "error": f"Prediction failed: {str(error)}"
        }), 500

# Download prediction report
@app.route("/download-report", methods=["POST"])
def download_report():

    try:
        customer_data = request.get_json(silent=True)

        if not customer_data:
            return jsonify({
                "error": "No customer data provided."
            }), 400

                # Validate all customer input
        validate_customer_data(customer_data)

        # Prepare customer data
        input_data = pd.DataFrame(
            [[customer_data[column] for column in FEATURE_COLUMNS]],
            columns=FEATURE_COLUMNS
        )

        numeric_columns = [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        for column in numeric_columns:
            input_data[column] = pd.to_numeric(
                input_data[column],
                errors="raise"
            )

        # Generate prediction
        prediction = int(model.predict(input_data)[0])

        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        churn_percentage = round(probability * 100, 2)

        if churn_percentage < 30:
            risk_level = "Low"
        elif churn_percentage < 60:
            risk_level = "Medium"
        else:
            risk_level = "High"

        # Create report
        report = input_data.copy()

        report["Prediction"] = (
            "Churn" if prediction == 1 else "No Churn"
        )
        report["Churn Probability"] = churn_percentage
        report["Risk Level"] = risk_level

        csv_data = report.to_csv(index=False)

        return Response(
            csv_data,
            mimetype="text/csv",
            headers={
                "Content-Disposition":
                "attachment; filename=customer_churn_report.csv"
            }
        )

    except (ValueError, TypeError) as error:
        return jsonify({
            "error": f"Invalid customer input: {str(error)}"
        }), 400

    except Exception as error:
        return jsonify({
            "error": f"Report generation failed: {str(error)}"
        }), 500
# Run Flask application
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
