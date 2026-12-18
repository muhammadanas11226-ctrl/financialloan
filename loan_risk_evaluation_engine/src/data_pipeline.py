from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ["income", "credit_score", "repayment_history", "debt_to_income", "employment"]
TARGET = "default"

def create_demo_dataset(path: str | Path, n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create clearly-labelled demo data when the original project CSV is unavailable."""
    rng = np.random.default_rng(seed)
    income = rng.integers(18000, 180001, n)
    credit = rng.integers(300, 851, n)
    repayment = rng.choice(["Poor", "Fair", "Good"], n, p=[0.27, 0.34, 0.39])
    dti = np.clip(rng.normal(0.36, 0.16, n), 0.03, 0.95)
    employment = rng.choice(["Salaried", "Self-employed", "Business", "Unemployed"], n,
                            p=[0.52, 0.20, 0.20, 0.08])
    # Transparent synthetic target rule with noise; this is not real lender data.
    risk = (0.34 * (credit < 580) + 0.30 * (repayment == "Poor") +
            0.20 * (dti > 0.48) + 0.10 * (employment == "Unemployed") +
            0.06 * (income < 30000) + rng.normal(0, 0.16, n))
    cutoff = np.quantile(risk, 0.521)
    default = (risk >= cutoff).astype(int)
    df = pd.DataFrame({
        "income": income, "credit_score": credit,
        "repayment_history": repayment, "debt_to_income": dti.round(3),
        "employment": employment, "default": default
    })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df

def load_dataset(path: str | Path):
    path = Path(path)
    if not path.exists():
        return create_demo_dataset(path)
    df = pd.read_csv(path)
    required = set(FEATURES + [TARGET])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    df = df[FEATURES + [TARGET]].copy()
    df["income"] = pd.to_numeric(df["income"], errors="coerce")
    df["credit_score"] = pd.to_numeric(df["credit_score"], errors="coerce")
    df["debt_to_income"] = pd.to_numeric(df["debt_to_income"], errors="coerce")
    df.loc[df["income"] < 0, "income"] = np.nan
    for col in ["income", "credit_score", "debt_to_income"]:
        df[col] = df[col].fillna(df[col].median())
    for col in ["repayment_history", "employment"]:
        df[col] = df[col].astype("string").str.strip().str.title()
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    df["default"] = df["default"].replace({"Yes": 1, "No": 0, "yes": 1, "no": 0})
    df["default"] = pd.to_numeric(df["default"], errors="coerce").fillna(0).astype(int)
    df["default"] = df["default"].clip(0, 1)
    return df.drop_duplicates().reset_index(drop=True)
