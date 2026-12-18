def utility_agent(default_probability: float, affordable: bool, nb_prediction: int,
                  tree_prediction: int):
    """Transparent rule-based utility agent; scores are illustrative, not policy."""
    p = float(default_probability)
    if not affordable:
        scores = {"Approve Loan": 0.05, "Reject Loan": 0.55, "Manual Review": 0.40}
    elif p < 0.25 and nb_prediction == 0 and tree_prediction == 0:
        scores = {"Approve Loan": 0.85, "Reject Loan": 0.05, "Manual Review": 0.10}
    elif p > 0.65 or (nb_prediction == 1 and tree_prediction == 1):
        scores = {"Approve Loan": 0.05, "Reject Loan": 0.80, "Manual Review": 0.15}
    else:
        scores = {"Approve Loan": 0.15, "Reject Loan": 0.20, "Manual Review": 0.65}
    decision = max(scores, key=scores.get)
    return {"decision": decision, "scores": scores}
