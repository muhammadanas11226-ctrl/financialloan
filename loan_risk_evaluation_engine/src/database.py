
import sqlite3
from pathlib import Path
import json
import uuid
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
        CREATE TABLE IF NOT EXISTS applicants (
            applicant_id TEXT PRIMARY KEY,
            applicant_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            applicant_id TEXT,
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

        columns = [
            row["name"] for row in
            conn.execute("PRAGMA table_info(evaluations)")
        ]

        if "applicant_id" not in columns:
            conn.execute(
                "ALTER TABLE evaluations ADD COLUMN applicant_id TEXT"
            )

        conn.commit()


def register_applicant(name):
    initialize_db()
    applicant_id = "APP-" + uuid.uuid4().hex[:10].upper()

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO applicants
            (applicant_id, applicant_name, created_at)
            VALUES (?, ?, ?)
        """, (
            applicant_id,
            name,
            datetime.now().isoformat(timespec="seconds")
        ))

    return applicant_id


def find_applicant(applicant_id):
    initialize_db()
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM applicants WHERE applicant_id = ?",
            (applicant_id,)
        ).fetchone()


def save_evaluation(data):
    initialize_db()

    fields = [
        "created_at", "applicant_id", "applicant_name",
        "income", "credit_score", "repayment_history",
        "debt_to_income", "employment", "requested_amount",
        "interest_rate", "tenure_months", "emi",
        "default_probability", "nb_prediction",
        "tree_prediction", "affordability_status",
        "recommendation", "utility_scores"
    ]

    row = {
        **data,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "utility_scores": json.dumps(data["utility_scores"])
    }

    with get_connection() as conn:
        cur = conn.execute(
            f"INSERT INTO evaluations ({','.join(fields)}) "
            f"VALUES ({','.join(['?'] * len(fields))})",
            [row.get(k) for k in fields]
        )
        return cur.lastrowid


def get_history(limit=500):
    initialize_db()
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM evaluations ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()


def get_applicant_history(applicant_id):
    initialize_db()
    with get_connection() as conn:
        return conn.execute("""
            SELECT * FROM evaluations
            WHERE applicant_id = ?
            ORDER BY id DESC
        """, (applicant_id,)).fetchall()
