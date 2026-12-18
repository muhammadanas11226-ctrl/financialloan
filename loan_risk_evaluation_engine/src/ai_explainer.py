import os

def explain_result(payload: dict) -> str:
    """Optional LLM explanation. Falls back safely when no API key/package is configured."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return ("AI explanation service is not configured. The result above was produced by "
                "the local Naïve Bayes, Decision Tree and utility-agent components.")
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key)
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": (
                    "Explain a loan-risk demo result in plain, neutral language. "
                    "Do not claim certainty, do not invent facts, and state that this is "
                    "decision support rather than an actual lending decision. Keep under 130 words."
                )},
                {"role": "user", "content": str(payload)}
            ]
        )
        return response.choices[0].message.content or "No explanation was returned."
    except Exception as exc:
        return f"Optional AI explanation unavailable ({type(exc).__name__}). Local ML results are unaffected."
