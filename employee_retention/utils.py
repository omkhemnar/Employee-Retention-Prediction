import pandas as pd
import numpy as np
import os
import csv
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# 1. RISK SCORING & CATEGORISATION
# ─────────────────────────────────────────────────────────────

def calculate_risk_score(leave_probability: float) -> int:
    """Convert raw probability [0.0, 1.0] → Risk Score [0, 100]."""
    return round(float(leave_probability) * 100)


def get_risk_category(score: int) -> str:
    """
    Categorise a risk score into a named risk level.
    0–40  = Low Risk
    41–70 = Medium Risk
    71–100 = High Risk
    """
    if score <= 40:
        return "Low Risk"
    elif score <= 70:
        return "Medium Risk"
    else:
        return "High Risk"


def get_risk_color(category: str) -> str:
    """Return a CSS class / color name for the risk category."""
    return {
        "Low Risk":    "tertiary",
        "Medium Risk": "secondary",
        "High Risk":   "error",
    }.get(category, "on-surface")


# ─────────────────────────────────────────────────────────────
# 2. ENHANCED RECOMMENDATION ENGINE (Rule-based + weighted)
# ─────────────────────────────────────────────────────────────

RECOMMENDATION_RULES = [
    {
        "condition": lambda d: d.get("JobSatisfaction", 3) < 2,
        "message":   "💬 Engagement Program: Job satisfaction is critically low (Level {JobSatisfaction}). "
                     "Schedule a 1-on-1 interview to surface pain points and align role expectations.",
        "priority":  1,
    },
    {
        "condition": lambda d: d.get("WorkLifeBalance", 3) < 2,
        "message":   "⚖️ Flexible Work Policy: Work-life balance is poor (Level {WorkLifeBalance}). "
                     "Offer remote working days, flexible hours, or additional PTO immediately.",
        "priority":  1,
    },
    {
        "condition": lambda d: d.get("WorkHoursPerDay", 8) > 10,
        "message":   "⏱️ Workload Reduction: Employee is averaging {WorkHoursPerDay:.1f} hrs/day. "
                     "Redistribute tasks or bring in additional headcount to prevent burnout.",
        "priority":  2,
    },
    {
        "condition": lambda d: d.get("YearsSinceLastPromotion", 0) > 3,
        "message":   "📈 Promotion Review: No promotion in {YearsSinceLastPromotion} years. "
                     "Develop a clear advancement roadmap or fast-track a role transition.",
        "priority":  1,
    },
    {
        "condition": lambda d: d.get("MonthlyIncome", 5000) < 3500,
        "message":   "💰 Salary Increment: Monthly income (${MonthlyIncome}) is below market parity. "
                     "Conduct a compensation benchmarking review and adjust accordingly.",
        "priority":  1,
    },
    {
        "condition": lambda d: d.get("MonthlyIncome", 5000) < 6000 and d.get("YearsAtCompany", 0) > 5,
        "message":   "💰 Loyalty Bonus: Tenure of {YearsAtCompany} years with below-market pay detected. "
                     "Consider a retention bonus to acknowledge long-term commitment.",
        "priority":  2,
    },
    {
        "condition": lambda d: d.get("PerformanceRating", 3) >= 4 and d.get("YearsSinceLastPromotion", 0) > 2,
        "message":   "🚀 Fast-Track Promotion: High performer (Rating {PerformanceRating}/4) with "
                     "no promotion in {YearsSinceLastPromotion} years. Prioritise for leadership pipeline.",
        "priority":  1,
    },
    {
        "condition": lambda d: d.get("JobSatisfaction", 3) < 3 and d.get("MonthlyIncome", 5000) > 8000,
        "message":   "🧠 Meaning & Impact Program: High earner with low satisfaction — compensation is not "
                     "the issue. Explore role enrichment, mentorship, or internal mobility opportunities.",
        "priority":  2,
    },
    {
        "condition": lambda d: d.get("YearsAtCompany", 0) < 2,
        "message":   "🎓 Onboarding & Mentorship: Short tenure ({YearsAtCompany} yrs) increases flight risk. "
                     "Assign a senior buddy and establish a 90-day structured check-in cadence.",
        "priority":  2,
    },
    {
        "condition": lambda d: True,   # Default catch-all
        "message":   "🌟 Continuous Recognition: Acknowledge achievements regularly, monitor peer "
                     "relationships, and ensure strategic alignment with company mission.",
        "priority":  3,
    },
]


def generate_recommendations(inputs: dict, max_recs: int = 5) -> list:
    """
    Priority-ranked rule-based recommendation engine.
    Returns 3–5 human-readable HR suggestions.
    """
    triggered = []
    for rule in RECOMMENDATION_RULES:
        try:
            if rule["condition"](inputs):
                msg = rule["message"].format(**{k: inputs.get(k, "?") for k in inputs})
                triggered.append((rule["priority"], msg))
        except Exception:
            continue

    # Sort by priority (1 = most important), then deduplicate, limit to max_recs
    triggered.sort(key=lambda x: x[0])
    seen = set()
    result = []
    for _, msg in triggered:
        if msg not in seen:
            seen.add(msg)
            result.append(msg)
        if len(result) >= max_recs:
            break

    return result if result else [
        "🌟 No critical risk factors detected. Maintain current engagement and recognition cadence."
    ]


# ─────────────────────────────────────────────────────────────
# 3. EXPLAINABLE AI — TOP CONTRIBUTING FACTORS
# ─────────────────────────────────────────────────────────────

def get_top_contributing_factors(model, input_df, n: int = 3) -> list:
    """
    Uses SHAP TreeExplainer to produce local feature attributions.
    Falls back to global feature importance if SHAP fails.
    Returns list of (feature_name, impact_value, scaled_input_value).
    """
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_output = explainer(input_df)

        # SHAP ≥ 0.41 returns Explanation object; older returns ndarray list
        if hasattr(shap_output, "values"):
            sv = shap_output.values[0]
            # binary classification: shape may be (n_features, 2)
            if sv.ndim == 2:
                sv = sv[:, 1]
        else:
            raw = shap_output
            if isinstance(raw, list):
                sv = np.array(raw[1][0])
            else:
                sv = raw[0] if raw.ndim == 2 else raw

        feature_names = input_df.columns.tolist()
        impacts = [
            (feature_names[i], float(sv[i]), float(input_df.iloc[0, i]))
            for i in range(len(feature_names))
        ]
        impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        return impacts[:n]

    except Exception as e:
        print(f"[SHAP fallback] {e}")
        importances = model.feature_importances_
        feature_names = input_df.columns.tolist()
        impacts = [
            (feature_names[i], float(importances[i]), float(input_df.iloc[0, i]))
            for i in range(len(feature_names))
        ]
        impacts.sort(key=lambda x: x[1], reverse=True)
        return impacts[:n]


def factor_direction_label(impact: float) -> str:
    return "Increased Risk" if impact > 0 else "Decreased Risk"


# ─────────────────────────────────────────────────────────────
# 4. HISTORICAL TRACKING
# ─────────────────────────────────────────────────────────────

HISTORY_FILE = "prediction_history.csv"
HISTORY_COLUMNS = [
    "timestamp", "Age", "MonthlyIncome", "JobSatisfaction", "WorkLifeBalance",
    "YearsAtCompany", "YearsSinceLastPromotion", "PerformanceRating",
    "WorkHoursPerDay", "risk_score", "risk_category", "prediction_label",
]


def save_prediction_to_history(inputs: dict, result: dict):
    """Appends a prediction record to prediction_history.csv."""
    row = {
        "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Age":              inputs.get("Age"),
        "MonthlyIncome":    inputs.get("MonthlyIncome"),
        "JobSatisfaction":  inputs.get("JobSatisfaction"),
        "WorkLifeBalance":  inputs.get("WorkLifeBalance"),
        "YearsAtCompany":   inputs.get("YearsAtCompany"),
        "YearsSinceLastPromotion": inputs.get("YearsSinceLastPromotion"),
        "PerformanceRating": inputs.get("PerformanceRating"),
        "WorkHoursPerDay":  inputs.get("WorkHoursPerDay"),
        "risk_score":       result.get("risk_score"),
        "risk_category":    result.get("risk_category"),
        "prediction_label": result.get("status"),
    }

    file_exists = os.path.exists(HISTORY_FILE)
    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_prediction_history() -> pd.DataFrame:
    """Returns the prediction history as a DataFrame, newest first."""
    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    try:
        df = pd.read_csv(HISTORY_FILE)
        return df.iloc[::-1].reset_index(drop=True)   # newest first
    except Exception:
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def get_risk_trend(history_df: pd.DataFrame) -> str:
    """Returns '↑ Increasing', '↓ Decreasing', or '→ Stable' based on latest 5 entries."""
    if len(history_df) < 3:
        return "→ Insufficient data"
    recent = history_df["risk_score"].head(5).tolist()
    delta = recent[0] - recent[-1]   # newest - oldest (df is newest-first)
    if delta > 5:
        return "↑ Risk Increasing"
    elif delta < -5:
        return "↓ Risk Decreasing"
    else:
        return "→ Risk Stable"


# ─────────────────────────────────────────────────────────────
# 5. ANALYTICS INSIGHTS
# ─────────────────────────────────────────────────────────────

def generate_analytics_insights(df: pd.DataFrame) -> list:
    """
    Generates plain-English AI summary sentences from the EDA dataset.
    """
    insights = []
    try:
        attrition_col = "Attrition"
        if attrition_col not in df.columns:
            return ["Insufficient data to generate insights."]

        df = df.copy()
        df["_left"] = df[attrition_col].apply(
            lambda x: 1 if str(x).strip().lower() == "yes" else 0
        )
        rate = df["_left"].mean() * 100
        insights.append(
            f"📊 Overall attrition rate is {rate:.1f}% — "
            + ("above industry average of 13%. Immediate retention strategies are recommended."
               if rate > 13 else "within acceptable industry benchmarks.")
        )

        if "JobSatisfaction" in df.columns:
            low_sat = df[df["JobSatisfaction"] <= 2]["_left"].mean() * 100
            high_sat = df[df["JobSatisfaction"] >= 3]["_left"].mean() * 100
            insights.append(
                f"😟 Employees with low job satisfaction leave at {low_sat:.1f}% vs "
                f"{high_sat:.1f}% for satisfied employees — "
                f"a {low_sat - high_sat:.1f}% gap. Job engagement is a primary attrition driver."
            )

        if "MonthlyIncome" in df.columns:
            median_income = df["MonthlyIncome"].median()
            low_income_attr = df[df["MonthlyIncome"] < median_income]["_left"].mean() * 100
            insights.append(
                f"💰 Employees earning below the median income (${median_income:,.0f}/mo) "
                f"have a {low_income_attr:.1f}% attrition rate. Salary competitiveness is key."
            )

        if "YearsSinceLastPromotion" in df.columns:
            stagnant = df[df["YearsSinceLastPromotion"] > 3]["_left"].mean() * 100
            insights.append(
                f"📈 Employees with 3+ years since last promotion have a {stagnant:.1f}% "
                f"attrition rate. Career growth opportunities are a major retention lever."
            )

    except Exception as e:
        insights.append(f"Could not generate insights: {e}")

    return insights


# ─────────────────────────────────────────────────────────────
# 6. WHAT-IF ANALYSIS
# ─────────────────────────────────────────────────────────────

def what_if_predict(original_inputs: dict, changed_inputs: dict, pipeline, feature_names: list) -> dict:
    """
    Runs two predictions — original vs modified inputs — and returns the delta.
    `pipeline` should be the full sklearn Pipeline (scaler + model).
    """
    def _predict_prob(inputs_dict):
        df = pd.DataFrame([{f: inputs_dict.get(f, 0) for f in feature_names}])
        prob = pipeline.predict_proba(df)[0][1]
        return float(prob)

    orig_prob  = _predict_prob(original_inputs)
    new_prob   = _predict_prob(changed_inputs)

    orig_score = calculate_risk_score(orig_prob)
    new_score  = calculate_risk_score(new_prob)
    delta      = new_score - orig_score

    return {
        "original_score":   orig_score,
        "new_score":        new_score,
        "delta":            delta,
        "delta_direction":  "improved" if delta < 0 else ("worsened" if delta > 0 else "unchanged"),
        "original_category": get_risk_category(orig_score),
        "new_category":      get_risk_category(new_score),
    }
