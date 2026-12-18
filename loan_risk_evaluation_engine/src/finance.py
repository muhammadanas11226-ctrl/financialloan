def calculate_emi(principal: float, annual_rate_percent: float, months: int) -> float:
    if principal <= 0 or months <= 0:
        return 0.0
    monthly_rate = annual_rate_percent / 1200
    if monthly_rate == 0:
        return principal / months
    factor = (1 + monthly_rate) ** months
    return principal * monthly_rate * factor / (factor - 1)

def affordability(income: float, existing_dti: float, emi: float, max_total_dti: float = 0.45):
    """Affordability is a simple illustrative rule, not a lending decision."""
    if income <= 0:
        return {"affordable": False, "total_dti": 1.0, "available_emi": 0.0}
    existing_debt = income * max(0, existing_dti)
    available_emi = max(0, income * max_total_dti - existing_debt)
    total_dti = (existing_debt + emi) / income
    return {"affordable": emi <= available_emi, "total_dti": total_dti,
            "available_emi": available_emi}

def maximum_affordable_principal(income: float, existing_dti: float,
                                 annual_rate: float, months: int,
                                 max_total_dti: float = 0.45):
    available = affordability(income, existing_dti, 0, max_total_dti)["available_emi"]
    if months <= 0:
        return 0.0
    monthly_rate = annual_rate / 1200
    if monthly_rate == 0:
        return available * months
    factor = (1 + monthly_rate) ** months
    return available * (factor - 1) / (monthly_rate * factor)
