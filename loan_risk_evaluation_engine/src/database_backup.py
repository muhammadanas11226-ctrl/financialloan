import sqlite3
from pathlib import Path
import json
from datetime import datetime

DB_PATH = Path("database/loan_evaluations.db")

def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def initialize_db():
    with get_connection() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            applicant_name TEXT,
            income REAL NOT NULL,
            credit_score INTEGER NOT NULL,
            repayment_history TEXT NOT NULL,
            debt_to_income REAL NOT NULL,
            employment TEXT NOT NULL,
            requested_amount REAL NOT NULL,
            interest_rate REAL NOT NULL,
            tenure_months INTEGER NOT NULL,
            emi REAL NOT NULL,
            default_probability REAL NOT NULL,
            nb_prediction INTEGER NOT NULL,
            tree_prediction INTEGER NOT NULL,
            affordability_status TEXT NOT NULL,
            recommendation TEXT NOT NULL,
            utility_scores TEXT NOT NULL
        )
        """)
        conn.commit()

def save_evaluation(data):
    initialize_db()
    fields = ["created_at", "applicant_name", "income", "credit_score", "repayment_history",
              "debt_to_income", "employment", "requested_amount", "interest_rate",
              "tenure_months", "emi", "default_probability", "nb_prediction",
              "tree_prediction", "affordability_status", "recommendation", "utility_scores"]
    row = {**data, "created_at": datetime.now().isoformat(timespec="seconds"),
           "utility_scores": json.dumps(data["utility_scores"])}
    with get_connection() as conn:
        cur = conn.execute(
            f"INSERT INTO evaluations ({','.join(fields)}) VALUES ({','.join(['?']*len(fields))})",
            [row.get(k) for k in fields]
        )
        conn.commit()
        return cur.lastrowid

def get_history(limit=500):
    initialize_db()
    with get_connection() as conn:
        return conn.execute("SELECT * FROM evaluations ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
