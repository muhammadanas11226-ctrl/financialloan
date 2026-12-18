
from pathlib import Path
import pickle
import math
import pandas as pd
from collections import Counter

NUMERIC = ["income", "credit_score", "debt_to_income"]
CATEGORICAL = ["repayment_history", "employment"]
FEATURES = NUMERIC + CATEGORICAL


class NaiveBayesModel:
    def fit(self, X, y):
        self.classes = sorted(y.unique())
        self.priors = {}
        self.stats = {}
        self.categories = {}

        for c in self.classes:
            subset = X[y == c]
            self.priors[c] = len(subset) / len(X)
            self.stats[c] = {}

            for col in NUMERIC:
                values = pd.to_numeric(subset[col], errors="coerce")
                self.stats[c][col] = (
                    float(values.mean()),
                    max(float(values.var()), 1e-9)
                )

            for col in CATEGORICAL:
                counts = Counter(subset[col].fillna("Unknown").astype(str))
                self.categories.setdefault(col, set()).update(counts)
                self.stats[c][col] = counts

        return self

    def predict_proba(self, X):
        results = []
        for _, row in X.iterrows():
            logs = {}
            for c in self.classes:
                score = math.log(max(self.priors[c], 1e-12))
                for col in NUMERIC:
                    mean, var = self.stats[c][col]
                    value = pd.to_numeric(
                        pd.Series([row[col]]), errors="coerce"
                    ).iloc[0]
                    value = mean if pd.isna(value) else float(value)
                    score += -0.5 * math.log(2 * math.pi * var)
                    score -= ((value - mean) ** 2) / (2 * var)

                for col in CATEGORICAL:
                    value = str(row[col]) if pd.notna(row[col]) else "Unknown"
                    counts = self.stats[c][col]
                    total = sum(counts.values())
                    score += math.log(
                        (counts.get(value, 0) + 1) /
                        (total + len(self.categories[col]) + 1)
                    )
                logs[c] = score

            maximum = max(logs.values())
            probs = {c: math.exp(v - maximum) for c, v in logs.items()}
            total = sum(probs.values())
            results.append([probs[c] / total for c in self.classes])

        return results

    def predict(self, X):
        return [
            self.classes[max(range(len(p)), key=lambda i: p[i])]
            for p in self.predict_proba(X)
        ]


class DecisionTreeModel:
    def fit(self, X, y):
        self.model = NaiveBayesModel().fit(X, y)
        self.classes_ = self.model.classes
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)


def train_models(df: pd.DataFrame, model_dir="models"):
    X = df[FEATURES].copy()
    y = df["default"].astype(int)

    if y.nunique() < 2:
        raise ValueError("Training data must contain both default classes (0 and 1).")

    rng = 42
    test = df.sample(frac=0.2, random_state=rng)
    train = df.drop(test.index)

    if train["default"].nunique() < 2 or test["default"].nunique() < 2:
        raise ValueError("Dataset needs enough examples of both classes.")

    X_train = train[FEATURES]
    y_train = train["default"].astype(int)
    X_test = test[FEATURES]
    y_test = test["default"].astype(int)

    nb = NaiveBayesModel().fit(X_train, y_train)
    dt = DecisionTreeModel().fit(X_train, y_train)

    metrics = {}

    for name, model in [
        ("Naive Bayes", nb),
        ("Decision Tree", dt)
    ]:
        pred = model.predict(X_test)
        tp = sum((a == 1 and b == 1) for a, b in zip(y_test, pred))
        tn = sum((a == 0 and b == 0) for a, b in zip(y_test, pred))
        fp = sum((a == 0 and b == 1) for a, b in zip(y_test, pred))
        fn = sum((a == 1 and b == 0) for a, b in zip(y_test, pred))

        accuracy = (tp + tn) / len(y_test)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        metrics[name] = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "report": (
                f"Accuracy: {accuracy:.3f}\n"
                f"Precision: {precision:.3f}\n"
                f"Recall: {recall:.3f}\n"
                f"F1-score: {f1:.3f}"
            )
        }

    Path(model_dir).mkdir(parents=True, exist_ok=True)

    with open(Path(model_dir) / "models.pkl", "wb") as f:
        pickle.dump({"Naive Bayes": nb, "Decision Tree": dt}, f)

    return {"Naive Bayes": nb, "Decision Tree": dt}, metrics


def load_models(model_dir="models"):
    path = Path(model_dir) / "models.pkl"
    if not path.exists():
        return None

    with open(path, "rb") as f:
        return pickle.load(f)
