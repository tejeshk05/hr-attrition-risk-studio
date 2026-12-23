"""Human-readable labels, styling, explanations, and recommendations for the HR Attrition UI."""
from __future__ import annotations

import pandas as pd

# ── Palette (aligned with .streamlit/config.toml) ────────────────────────────
TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
SLATE = "#16263A"
SLATE_MUTED = "#52657A"
BORDER = "#DCE5EC"
SURFACE = "#FFFFFF"
CANVAS = "#F7F9FB"
AMBER = "#B45309"
AMBER_BG = "#FEF3C7"
RED = "#B91C1C"
RED_BG = "#FEE2E2"
GREEN_BG = "#DCFCE7"

# ── Human-readable display labels for encoded fields ─────────────────────────
FIELD_LABELS: dict[str, str] = {
    "Age": "Age",
    "BusinessTravel": "Business Travel",
    "DailyRate": "Daily Rate ($)",
    "Department": "Department",
    "DistanceFromHome": "Commute Distance (mi)",
    "Education": "Education Level",
    "EducationField": "Field of Study",
    "EnvironmentSatisfaction": "Work Environment Satisfaction",
    "Gender": "Gender",
    "HourlyRate": "Hourly Rate ($)",
    "JobInvolvement": "Job Involvement",
    "JobLevel": "Job Level",
    "JobRole": "Job Role",
    "JobSatisfaction": "Job Satisfaction",
    "MaritalStatus": "Marital Status",
    "MonthlyIncome": "Monthly Income ($)",
    "MonthlyRate": "Monthly Rate ($)",
    "NumCompaniesWorked": "Prior Employers",
    "OverTime": "Works Overtime",
    "PercentSalaryHike": "Last Salary Hike (%)",
    "PerformanceRating": "Performance Rating",
    "RelationshipSatisfaction": "Team Relationship Satisfaction",
    "StockOptionLevel": "Stock Option Level",
    "TotalWorkingYears": "Total Career Experience (yrs)",
    "TrainingTimesLastYear": "Trainings Last Year",
    "WorkLifeBalance": "Work-Life Balance",
    "YearsAtCompany": "Tenure at Company (yrs)",
    "YearsInCurrentRole": "Years in Current Role",
    "YearsSinceLastPromotion": "Years Since Last Promotion",
    "YearsWithCurrManager": "Years With Current Manager",
}

SCALE_LABELS: dict[str, dict[int | str, str]] = {
    "Education": {
        1: "1 · Below College",
        2: "2 · College",
        3: "3 · Bachelor's",
        4: "4 · Master's",
        5: "5 · Doctorate",
    },
    "EnvironmentSatisfaction": {
        1: "1 · Low",
        2: "2 · Medium",
        3: "3 · High",
        4: "4 · Very High",
    },
    "JobInvolvement": {
        1: "1 · Low",
        2: "2 · Medium",
        3: "3 · High",
        4: "4 · Very High",
    },
    "JobSatisfaction": {
        1: "1 · Low",
        2: "2 · Medium",
        3: "3 · High",
        4: "4 · Very High",
    },
    "RelationshipSatisfaction": {
        1: "1 · Low",
        2: "2 · Medium",
        3: "3 · High",
        4: "4 · Very High",
    },
    "WorkLifeBalance": {
        1: "1 · Poor",
        2: "2 · Good",
        3: "3 · Better",
        4: "4 · Best",
    },
    "PerformanceRating": {
        3: "3 · Excellent",
        4: "4 · Outstanding",
    },
    "JobLevel": {
        1: "1 · Entry / IC1",
        2: "2 · Associate / IC2",
        3: "3 · Mid / Senior",
        4: "4 · Lead / Manager",
        5: "5 · Director / Exec",
    },
    "StockOptionLevel": {
        0: "0 · None",
        1: "1 · Basic",
        2: "2 · Enhanced",
        3: "3 · Executive",
    },
    "BusinessTravel": {
        "Non-Travel": "No travel",
        "Travel_Rarely": "Rare travel",
        "Travel_Frequently": "Frequent travel",
    },
}

# Field groupings organized by HR relevance (not raw column order)
CORE_DRIVER_FIELDS = [
    "OverTime",
    "MonthlyIncome",
    "JobRole",
    "JobLevel",
    "Age",
    "DistanceFromHome",
    "StockOptionLevel",
    "TotalWorkingYears",
    "YearsAtCompany",
    "MaritalStatus",
    "JobInvolvement",
    "BusinessTravel",
]

WELLBEING_FIELDS = [
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
    "RelationshipSatisfaction",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

ADVANCED_FIELDS = [
    "Department",
    "Education",
    "EducationField",
    "Gender",
    "NumCompaniesWorked",
    "YearsInCurrentRole",
    "TrainingTimesLastYear",
    "PercentSalaryHike",
    "PerformanceRating",
    "DailyRate",
    "HourlyRate",
    "MonthlyRate",
]

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}
.hero {
    background: linear-gradient(125deg, #16263A 0%, #134E4A 62%, #0F766E 100%);
    padding: 24px 28px;
    border-radius: 16px;
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
    box-shadow: 0 8px 24px rgba(22, 38, 58, 0.12);
}
.hero h1.hero-title,
.hero .hero-title {
    color: #FFFFFF !important;
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.hero .hero-sub {
    color: #D5E8E7 !important;
    margin: 6px 0 0;
    font-size: 0.96rem;
    max-width: 640px;
}
.hero-stats {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 12px;
    padding: 10px 14px;
    min-width: 112px;
    backdrop-filter: blur(4px);
}
.hero-pill-val {
    color: #FFFFFF;
    font-size: 1.18rem;
    font-weight: 700;
    line-height: 1.15;
}
.hero-pill-lbl {
    color: #CBE4E2;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-top: 2px;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #DCE5EC;
    border-radius: 12px;
    padding: 14px 16px;
    height: 100%;
    box-shadow: 0 1px 3px rgba(22, 38, 58, 0.04);
}
.kpi-label {
    color: #52657A;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.kpi-value {
    color: #16263A;
    font-size: 1.65rem;
    font-weight: 700;
    margin-top: 4px;
    line-height: 1.15;
}
.kpi-note {
    color: #52657A;
    font-size: 0.8rem;
    margin-top: 4px;
}
.risk-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.risk-low { background: #DCFCE7; color: #166534; }
.risk-mod { background: #FEF3C7; color: #92400E; }
.risk-high { background: #FEE2E2; color: #991B1B; }
.action-card {
    background: #FFFFFF;
    border: 1px solid #DCE5EC;
    border-left: 4px solid #0F766E;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}
.action-card.urgent { border-left-color: #B91C1C; }
.action-card.watch { border-left-color: #B45309; }
.action-title {
    color: #16263A;
    font-size: 0.92rem;
    font-weight: 700;
    margin-bottom: 3px;
}
.action-body {
    color: #425466;
    font-size: 0.85rem;
    line-height: 1.4;
}
.insight-strip {
    background: #F0F9F8;
    border: 1px solid #B7E4DF;
    border-radius: 12px;
    padding: 14px 18px;
    margin-top: 8px;
    margin-bottom: 14px;
}
.insight-strip strong { color: #0F766E; }
.section-sub {
    color: #52657A;
    font-size: 0.9rem;
    margin-top: -6px;
    margin-bottom: 12px;
}
.small-note {
    color: #64748B;
    font-size: 0.78rem;
}
/* Clean metric cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE5EC;
    border-left: 4px solid #0F766E;
    border-radius: 10px;
    padding: 12px 14px;
}
/* Cleaner tabs */
button[data-baseweb="tab"] {
    font-size: 0.94rem;
    font-weight: 600;
    padding: 10px 18px;
}
</style>
"""


def fmt_option(col: str, val) -> str:
    mapping = SCALE_LABELS.get(col)
    if mapping and val in mapping:
        return mapping[val]
    return str(val).replace("_", " ")


def risk_tier(prob: float, threshold: float = 0.50) -> tuple[str, str, str]:
    """Return (label, css_class, color_hex) using threshold-aware risk bands."""
    high_cut = max(threshold, 0.45)
    mod_cut = max(0.20, high_cut * 0.5)
    if prob >= high_cut:
        return "High Risk", "risk-high", RED
    if prob >= mod_cut:
        return "Moderate Risk", "risk-mod", AMBER
    return "Low Risk", "risk-low", TEAL


def format_value_short(col: str, val) -> str:
    if col == "MonthlyIncome":
        return f"${int(val):,}"
    if col in SCALE_LABELS and val in SCALE_LABELS[col]:
        return SCALE_LABELS[col][val].split("· ")[-1]
    if col == "PercentSalaryHike":
        return f"{int(val)}%"
    if col == "DistanceFromHome":
        return f"{int(val)} mi"
    if "Years" in col:
        return f"{int(val)} yrs"
    return str(val).replace("_", " ")


def grouped_feature_importance(pre, model) -> pd.DataFrame:
    """Aggregate one-hot encoded importances back to their 30 original HR factors."""
    encoded_names = [n.split("__")[1] for n in pre.get_feature_names_out()]
    raw_features = sorted(list(pre.feature_names_in_), key=len, reverse=True)
    totals = {f: 0.0 for f in pre.feature_names_in_}

    for enc_name, imp in zip(encoded_names, model.feature_importances_):
        matched = next((f for f in raw_features if enc_name == f or enc_name.startswith(f + "_")), None)
        if matched is not None:
            totals[matched] += float(imp)

    out = pd.DataFrame(
        [{"Feature": k, "Label": FIELD_LABELS.get(k, k), "Importance": v} for k, v in totals.items()]
    )
    return out.sort_values("Importance", ascending=False).reset_index(drop=True)


def compute_local_drivers(
    values: dict,
    data: pd.DataFrame,
    features: list[str],
    predict_fn,
    top_n: int = 10,
) -> pd.DataFrame:
    """Model-derived local sensitivity: compare this employee vs typical company baseline."""
    base_prob = float(predict_fn(pd.DataFrame([values]))[0])

    baselines: dict[str, object] = {}
    for col in features:
        s = data[col]
        if s.dtype.kind in "iu" and s.nunique() > 5:
            baselines[col] = int(s.median())
        else:
            baselines[col] = s.mode().iloc[0]

    # Use sensible reference points for key actionable categories
    baselines["OverTime"] = "No"
    baselines["BusinessTravel"] = "Travel_Rarely"

    rows = []
    for col in features:
        ref = baselines[col]
        if values[col] == ref:
            continue
        alt = dict(values)
        alt[col] = ref
        alt_prob = float(predict_fn(pd.DataFrame([alt]))[0])
        impact = base_prob - alt_prob  # >0 means employee's current value pushes risk UP
        if abs(impact) >= 0.005:
            rows.append(
                {
                    "Feature": col,
                    "Label": FIELD_LABELS.get(col, col),
                    "Current": format_value_short(col, values[col]),
                    "Baseline": format_value_short(col, ref),
                    "ImpactPts": impact * 100,
                    "AbsImpact": abs(impact * 100),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["Feature", "Label", "Current", "Baseline", "ImpactPts", "AbsImpact"])
    return (
        pd.DataFrame(rows)
        .sort_values("AbsImpact", ascending=False)
        .head(top_n)
        .sort_values("ImpactPts", ascending=True)
        .reset_index(drop=True)
    )


def build_recommendations(values: dict, data: pd.DataFrame, prob: float, threshold: float) -> list[dict]:
    """Generate tailored, supportive retention suggestions tied to the employee's actual profile."""
    role = values["JobRole"]
    role_median_income = float(data.loc[data["JobRole"] == role, "MonthlyIncome"].median())
    recs: list[dict] = []

    if values["OverTime"] == "Yes":
        recs.append(
            {
                "priority": "urgent",
                "title": "Review workload & overtime hours",
                "body": "Overtime is the #1 predictor in this model (30.5% vs 10.4% attrition). "
                "Explore redistributing peak tasks or adding temporary support.",
            }
        )

    if values["MonthlyIncome"] < role_median_income * 0.85:
        gap = role_median_income - values["MonthlyIncome"]
        recs.append(
            {
                "priority": "urgent",
                "title": "Benchmark compensation against role peers",
                "body": f"Monthly income (${values['MonthlyIncome']:,}) is ${gap:,.0f} below the "
                f"{role} median (${role_median_income:,.0f}). Review pay band alignment or bonus eligibility.",
            }
        )

    if values["YearsSinceLastPromotion"] >= 3 and values["YearsAtCompany"] >= 3:
        recs.append(
            {
                "priority": "watch",
                "title": "Schedule a career progression check-in",
                "body": f"{values['YearsSinceLastPromotion']} years since last promotion. "
                "Clarify next-level milestones, stretch projects, or lateral growth paths.",
            }
        )

    if values["JobSatisfaction"] <= 2 or values["EnvironmentSatisfaction"] <= 2:
        recs.append(
            {
                "priority": "watch",
                "title": "Hold a confidential stay interview",
                "body": "Reported satisfaction is below average. Ask what feels energizing vs draining "
                "about day-to-day work, tooling, or team environment.",
            }
        )

    if values["WorkLifeBalance"] <= 2:
        recs.append(
            {
                "priority": "watch",
                "title": "Offer schedule flexibility",
                "body": "Work-life balance is rated low. Consider flexible hours, predictable deadlines, "
                "or encouraging unused PTO.",
            }
        )

    if values["BusinessTravel"] == "Travel_Frequently" or values["DistanceFromHome"] >= 18:
        recs.append(
            {
                "priority": "normal",
                "title": "Ease commute or travel strain",
                "body": "Frequent travel or a long commute adds fatigue. Explore remote days or "
                "reducing non-essential trips where feasible.",
            }
        )

    if values["StockOptionLevel"] == 0 and values["YearsAtCompany"] >= 2:
        recs.append(
            {
                "priority": "normal",
                "title": "Discuss long-term incentives",
                "body": "Employee currently has no stock options. For strong performers, equity or "
                "retention bonuses can strengthen long-term alignment.",
            }
        )

    if values["YearsAtCompany"] <= 2:
        recs.append(
            {
                "priority": "normal",
                "title": "Strengthen early-tenure mentoring",
                "body": "Employees in their first 2 years show higher mobility. Pair with a peer mentor "
                "and check in on onboarding goals and role clarity.",
            }
        )

    if not recs:
        if prob >= threshold:
            recs.append(
                {
                    "priority": "watch",
                    "title": "Open a proactive check-in",
                    "body": "The model sees a combination of subtle risk signals rather than one obvious issue. "
                    "A light, supportive 1:1 can uncover context data alone cannot see.",
                }
            )
        else:
            recs.append(
                {
                    "priority": "normal",
                    "title": "Keep up recognition & regular feedback",
                    "body": "Risk indicators look healthy today. Continue regular 1:1s, growth conversations, "
                    "and recognition to maintain engagement.",
                }
            )

    return recs[:4]


def quick_risk_signal(row: pd.Series, role_medians: dict[str, float]) -> str:
    """Fast, plain-English primary risk signal for batch tables."""
    signals = []
    if row["OverTime"] == "Yes":
        signals.append("Overtime")
    if row["MonthlyIncome"] < role_medians.get(row["JobRole"], 0) * 0.85:
        signals.append("Below-median pay")
    if row["JobSatisfaction"] <= 2:
        signals.append("Low job satisfaction")
    if row["WorkLifeBalance"] <= 2:
        signals.append("Low work-life balance")
    if row["YearsAtCompany"] <= 1:
        signals.append("Early tenure")
    if row["YearsSinceLastPromotion"] >= 4:
        signals.append("Long time since promo")
    if row["BusinessTravel"] == "Travel_Frequently":
        signals.append("Frequent travel")
    return " · ".join(signals[:2]) if signals else "No single flag"
