
import sqlite3
from pathlib import Path

# Find the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database file location
DATABASE_PATH = BASE_DIR / "database" / "churn_history.db"


def get_connection():
    """Create a connection to the SQLite database."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def create_table():
    """Create the prediction history table."""

    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            prediction TEXT NOT NULL,
            churn_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            customer_data TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


if __name__ == "__main__":
    create_table()
    print("Prediction history database created successfully!")
    print("Database location:", DATABASE_PATH)
