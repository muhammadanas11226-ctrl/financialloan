# Financial Loan Risk Evaluation Engine

A local academic prototype based on the uploaded Review 2 presentation.

## Features
- Streamlit frontend dashboard
- Python backend modules
- SQLite database for evaluation history
- Naïve Bayes and Decision Tree classifiers
- Default-risk probability indicator
- EMI and debt-to-income affordability calculation
- Utility-Based Agent: Approve / Reject / Manual Review
- Maximum affordable principal estimate
- Model metrics and confusion matrices
- Optional OpenAI-generated explanation

## 1. Requirements
- Python 3.10 or newer
- VS Code
- Internet connection only to install packages / optionally call OpenAI

## 2. Open in VS Code
Extract the ZIP, then open the `loan_risk_evaluation_engine` folder in VS Code.
Open Terminal > New Terminal.

### Windows PowerShell
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use:
```powershell
.venv\Scripts\activate.bat
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser, usually at `http://localhost:8501`.

## 3. Dataset
The uploaded PPT describes a 1,000-row dataset but did not include the actual CSV file. The project therefore creates `data/loan_data.csv` automatically on first run using **synthetic demonstration data** with the same six fields:
- `income`
- `credit_score`
- `repayment_history`
- `debt_to_income`
- `employment`
- `default` (0 = No Default, 1 = Default)

Replace this CSV with your actual approved dataset before reporting results. Keep the same column names and target encoding. The app cleans missing numeric/categorical values and removes duplicates.

## 4. Optional OpenAI explanation
The ML models run locally without an API key. To enable the optional LLM explanation:
1. Copy `.env.example` to `.env`.
2. Add your own API key to `OPENAI_API_KEY`.
3. Keep the key private; do not commit or share `.env`.

The optional explanation is not used to calculate risk or decide the utility scores.

## 5. Important academic notes
- The PPT reports 90.5% Naïve Bayes and 90% Decision Tree accuracy. Those are reported presentation results, not guaranteed by this separate demo dataset. The app computes and displays its own test metrics.
- The demo data is synthetic, not customer or bank data.
- The utility scores and 45% DTI affordability threshold are illustrative and configurable, not bank policy.
- This is a learning prototype, not a real lending decision tool.

## Project structure
```text
loan_risk_evaluation_engine/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── data/
│   └── loan_data.csv          # generated on first run
├── database/
│   └── loan_evaluations.db    # generated on first run
├── models/
│   ├── naive_bayes.joblib     # generated on first run
│   └── decision_tree.joblib   # generated on first run
└── src/
    ├── __init__.py
    ├── data_pipeline.py
    ├── model.py
    ├── finance.py
    ├── agent.py
    ├── database.py
    └── ai_explainer.py
```

## Demo flow for your presentation
1. Open the Overview dashboard.
2. Explain the dataset and demo-data notice.
3. Open Evaluate Applicant and enter a sample profile.
4. Show the Naïve Bayes and Decision Tree outputs.
5. Explain EMI, total DTI and maximum affordable principal.
6. Show the utility scores and recommendation.
7. Save the evaluation and open Evaluation History.
8. Open Model Performance to show accuracy, precision, recall, F1 and confusion matrices.

## Suggested viva explanation
"This project is a machine-learning-based loan-risk evaluation prototype. It uses applicant financial attributes to estimate default risk through Naïve Bayes and Decision Tree classifiers. It separately calculates EMI and repayment affordability, then uses a utility-based agent to compare approval, rejection and manual-review actions. The application is built with Streamlit, Python and SQLite. An optional language-model explanation can describe the result, while the core predictions remain local."
