"""HR Attrition Risk Studio — meaningful, human-centered People Analytics UI."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from ui_helpers import (
    ADVANCED_FIELDS,
    AMBER,
    BORDER,
    CORE_DRIVER_FIELDS,
    CUSTOM_CSS,
    FIELD_LABELS,
    RED,
    SCALE_LABELS,
    SLATE,
    SLATE_MUTED,
    TEAL,
    WELLBEING_FIELDS,
    build_recommendations,
    compute_local_drivers,
    fmt_option,
    grouped_feature_importance,
    quick_risk_signal,
    risk_tier,
)

# ── Page setup & styles ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Attrition Risk Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

ROOT = Path(__file__).parent


@st.cache_resource
def load_artifacts():
    with open(ROOT / "gradient_boosting_model.pkl", "rb") as m, open(
        ROOT / "preprocessor_tree.pkl", "rb"
    ) as p:
        return pickle.load(m), pickle.load(p)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "HR.csv", encoding="utf-8-sig")


model, pre = load_artifacts()
data = load_data()
features = list(pre.feature_names_in_)
X_all = data[features]
y_all = (data["Attrition"] == "Yes").astype(int)
company_attrition_rate = float(y_all.mean())
role_medians = data.groupby("JobRole")["MonthlyIncome"].median().to_dict()
role_attrition_rates = data.groupby("JobRole")["Attrition"].apply(lambda s: (s == "Yes").mean()).to_dict()


def predict_proba(frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(pre.transform(frame[features]))[:, 1]


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=16, t=42, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=SLATE, size=12),
        title_font=dict(size=14, color=SLATE),
    )
    fig.update_xaxes(gridcolor="#E6EEF3", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E6EEF3", zerolinecolor="#CBD5E1")
    return fig


def get_median_profile() -> dict:
    row = {}
    for col in features:
        s = X_all[col]
        if s.dtype.kind in "iu" and s.nunique() > 5:
            row[col] = int(s.median())
        else:
            val = s.mode().iloc[0]
            row[col] = int(val) if s.dtype.kind in "iu" else val
    return row


def get_employee_profile(emp_num: int) -> dict:
    rec = data.loc[data["EmployeeNumber"] == emp_num, features].iloc[0]
    row = {}
    for col in features:
        val = rec[col]
        row[col] = int(val) if X_all[col].dtype.kind in "iu" else val
    return row


# Preset profiles grounded in real dataset records
PRESETS: dict[str, tuple[str, dict]] = {
    "Typical Employee (Baseline)": ("Company median / mode across all fields", get_median_profile()),
    "High Risk · Overworked Lab Tech (#19)": (
        "Works overtime, lower income, 4 yrs tenure",
        get_employee_profile(19),
    ),
    "Moderate Risk · Sales Rep (#27)": (
        "Sales role, no overtime, $3.4k monthly income",
        get_employee_profile(27),
    ),
    "Low Risk · Senior Scientist (#2)": (
        "No overtime, 10 yrs tenure, $5.1k income",
        get_employee_profile(2),
    ),
}

# Precompute test split once for sidebar preview + transparency tab
_, X_test, _, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
test_probs = predict_proba(X_test)

# ── Sidebar controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Risk Policy Settings")
    threshold = st.slider(
        "Flagging threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Employees at or above this probability are flagged for a supportive check-in. "
        "Lower catches more true leavers but creates more false alarms.",
    )
    flagged_pct = float((test_probs >= threshold).mean())
    recall_now = float(recall_score(y_test, test_probs >= threshold))
    st.caption(
        f"At **{threshold:.0%}**: flags **{flagged_pct:.0%}** of employees and catches "
        f"**{recall_now:.0%}** of actual leavers on the test set."
    )

    high_cut = max(threshold, 0.45)
    mod_cut = max(0.20, high_cut * 0.5)
    st.markdown(
        f"""
        <div style="font-size:0.8rem;line-height:1.6;margin:8px 0 12px;color:{SLATE_MUTED};">
          <span class="risk-badge risk-high">High</span> ≥ {high_cut:.0%}<br>
          <span class="risk-badge risk-mod" style="margin-top:4px;">Moderate</span> {mod_cut:.0%} – {high_cut - 0.01:.0%}<br>
          <span class="risk-badge risk-low" style="margin-top:4px;">Low</span> &lt; {mod_cut:.0%}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### Dataset Snapshot")
    st.caption(
        f"**{len(data):,}** employees · **{int(y_all.sum())}** left ({company_attrition_rate:.1%})\n\n"
        f"**{data['Department'].nunique()}** departments · **{data['JobRole'].nunique()}** job roles"
    )

    st.divider()
    st.info(
        "**Responsible Use:** Use risk scores solely to prompt supportive retention "
        "conversations — never for disciplinary, hiring, or termination decisions. "
        "This model includes sensitive fields such as age, gender, and marital status.",
        icon="🤝",
    )

    st.divider()
    st.markdown(
        f"""
        <div style="font-size:0.8rem;line-height:1.5;color:{SLATE_MUTED};">
          <div style="font-weight:700;color:{SLATE};">Built by D.Tejesh Kumar</div>
          <a href="https://github.com/tejeshk05" target="_blank" style="color:{TEAL};text-decoration:none;font-weight:600;">
            github.com/tejeshk05
          </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Executive Hero Header ────────────────────────────────────────────────────
ot_yes_rate = float((data.loc[data["OverTime"] == "Yes", "Attrition"] == "Yes").mean())
ot_no_rate = float((data.loc[data["OverTime"] == "No", "Attrition"] == "Yes").mean())

st.markdown(
    f"""
    <div class="hero">
      <div>
        <h1 class="hero-title">HR Attrition Risk Studio</h1>
        <p class="hero-sub">
          Understand why employees leave, identify who may need support, and test practical
          retention scenarios — powered by a Gradient Boosting classifier.
        </p>
      </div>
      <div class="hero-stats">
        <div class="hero-pill">
          <div class="hero-pill-val">{len(data):,}</div>
          <div class="hero-pill-lbl">Employees</div>
        </div>
        <div class="hero-pill">
          <div class="hero-pill-val">{company_attrition_rate:.1%}</div>
          <div class="hero-pill-lbl">Attrition Rate</div>
        </div>
        <div class="hero-pill">
          <div class="hero-pill-val">{ot_yes_rate / ot_no_rate:.1f}×</div>
          <div class="hero-pill-lbl">Overtime Risk</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Main Navigation Tabs ─────────────────────────────────────────────────────
tab_overview, tab_single, tab_batch, tab_model = st.tabs(
    [
        "📊 Workforce Overview",
        "👤 Assess Employee",
        "📋 Team Risk Scan",
        "🔎 Model Transparency",
    ]
)

# =============================================================================
# TAB 1 — WORKFORCE OVERVIEW
# =============================================================================
with tab_overview:
    f1, f2, f3 = st.columns([2, 1.5, 2.5])
    sel_depts = f1.multiselect(
        "Filter by department",
        options=sorted(data["Department"].unique().tolist()),
        default=sorted(data["Department"].unique().tolist()),
    )
    ot_filter = f2.radio(
        "Overtime status",
        options=["All", "Yes", "No"],
        horizontal=True,
    )
    if not sel_depts:
        sel_depts = sorted(data["Department"].unique().tolist())

    view = data[data["Department"].isin(sel_depts)].copy()
    if ot_filter != "All":
        view = view[view["OverTime"] == ot_filter]
    view["Left"] = (view["Attrition"] == "Yes").astype(int)

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    attr_rate = float(view["Left"].mean()) if len(view) else 0.0
    delta_pts = (attr_rate - company_attrition_rate) * 100
    ot_share = float((view["OverTime"] == "Yes").mean()) if len(view) else 0.0
    med_inc_left = view.loc[view["Left"] == 1, "MonthlyIncome"].median()
    med_inc_stay = view.loc[view["Left"] == 0, "MonthlyIncome"].median()

    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Employees in View</div>'
            f'<div class="kpi-value">{len(view):,}</div>'
            f'<div class="kpi-note">{int(view["Left"].sum())} left · {int((view["Left"]==0).sum())} stayed</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        delta_txt = f"{delta_pts:+.1f} pts vs company" if len(view) < len(data) else "Company baseline"
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Attrition Rate</div>'
            f'<div class="kpi-value">{attr_rate:.1%}</div>'
            f'<div class="kpi-note">{delta_txt}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        ot_sub = (
            f'{view.loc[view["OverTime"]=="Yes","Left"].mean():.1%} leave rate'
            if (view["OverTime"] == "Yes").any()
            else "No overtime staff in filter"
        )
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Working Overtime</div>'
            f'<div class="kpi-value">{ot_share:.1%}</div>'
            f'<div class="kpi-note">{ot_sub}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        inc_txt = f"${med_inc_left:,.0f}" if pd.notna(med_inc_left) else "—"
        stay_txt = f"vs ${med_inc_stay:,.0f} for stayers" if pd.notna(med_inc_stay) else ""
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Median Pay (Leavers)</div>'
            f'<div class="kpi-value">{inc_txt}</div>'
            f'<div class="kpi-note">{stay_txt}</div></div>',
            unsafe_allow_html=True,
        )

    # Dynamic takeaway strip
    role_summary = view.groupby("JobRole")["Left"].agg(["mean", "count"]).reset_index()
    top_role_row = role_summary.sort_values("mean", ascending=False).iloc[0]
    early_rate = view.loc[view["YearsAtCompany"] <= 2, "Left"].mean() if (view["YearsAtCompany"] <= 2).any() else 0
    st.markdown(
        f"""
        <div class="insight-strip">
          <strong>Key Takeaways:</strong>
          Highest attrition is among <strong>{top_role_row['JobRole']}</strong>
          ({top_role_row['mean']:.1%} across {int(top_role_row['count'])} employees).
          Employees in their <strong>first 2 years</strong> leave at <strong>{early_rate:.1%}</strong>.
          Overtime workers across the company leave at <strong>{ot_yes_rate:.1%}</strong> vs
          <strong>{ot_no_rate:.1%}</strong> without overtime.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 1 charts
    c1, c2 = st.columns(2)
    with c1:
        role_df = role_summary.sort_values("mean", ascending=True)
        fig_role = px.bar(
            role_df,
            x="mean",
            y="JobRole",
            orientation="h",
            title="Attrition Rate by Job Role",
            text=role_df["mean"].map(lambda v: f"{v:.1%}"),
            hover_data={"count": True, "mean": ":.1%"},
            labels={"mean": "Attrition Rate", "JobRole": "", "count": "Headcount"},
            color="mean",
            color_continuous_scale=["#99F6E4", TEAL, RED],
        )
        fig_role.add_vline(
            x=company_attrition_rate,
            line_dash="dash",
            line_color=SLATE,
            annotation_text=f"Avg {company_attrition_rate:.1%}",
            annotation_position="top",
        )
        fig_role.update_xaxes(tickformat=".0%")
        fig_role.update_traces(textposition="outside")
        fig_role.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig_role, 360), width="stretch")

    with c2:
        ot_dept = (
            view.groupby(["Department", "OverTime"])["Left"]
            .mean()
            .reset_index()
            .assign(OverTimeLabel=lambda d: d["OverTime"].map({"No": "No Overtime", "Yes": "Overtime"}))
        )
        fig_ot = px.bar(
            ot_dept,
            x="Department",
            y="Left",
            color="OverTimeLabel",
            barmode="group",
            title="Overtime Impact by Department",
            text=ot_dept["Left"].map(lambda v: f"{v:.0%}"),
            labels={"Left": "Attrition Rate", "OverTimeLabel": ""},
            color_discrete_map={"No Overtime": TEAL, "Overtime": RED},
        )
        fig_ot.update_yaxes(tickformat=".0%", range=[0, max(0.45, ot_dept["Left"].max() * 1.2)])
        fig_ot.update_traces(textposition="outside")
        fig_ot.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(style_fig(fig_ot, 360), width="stretch")

    # Row 2 charts
    c3, c4 = st.columns(2)
    with c3:
        bins = [0, 3000, 5000, 8000, 12000, 25000]
        labels = ["< $3k", "$3k–$5k", "$5k–$8k", "$8k–$12k", "$12k+"]
        tmp = view.copy()
        tmp["PayBand"] = pd.cut(tmp["MonthlyIncome"], bins=bins, labels=labels, include_lowest=True)
        pay_df = tmp.groupby("PayBand", observed=False)["Left"].agg(["mean", "count"]).reset_index()
        fig_pay = px.bar(
            pay_df,
            x="PayBand",
            y="mean",
            title="Attrition Rate by Monthly Income Band",
            text=pay_df["mean"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "—"),
            labels={"PayBand": "Monthly Income", "mean": "Attrition Rate", "count": "Headcount"},
            hover_data={"count": True},
            color_discrete_sequence=[TEAL],
        )
        fig_pay.update_yaxes(tickformat=".0%")
        fig_pay.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig_pay, 340), width="stretch")

    with c4:
        factor_choice = st.radio(
            "Explore attrition by wellbeing factor",
            options=["JobSatisfaction", "WorkLifeBalance", "EnvironmentSatisfaction", "JobInvolvement"],
            format_func=lambda k: FIELD_LABELS[k],
            horizontal=True,
            label_visibility="collapsed",
        )
        sat_df = view.groupby(factor_choice)["Left"].agg(["mean", "count"]).reset_index()
        sat_df["Label"] = sat_df[factor_choice].map(lambda v: fmt_option(factor_choice, v))
        fig_sat = px.bar(
            sat_df,
            x="Label",
            y="mean",
            title=f"Attrition Rate by {FIELD_LABELS[factor_choice]}",
            text=sat_df["mean"].map(lambda v: f"{v:.1%}"),
            hover_data={"count": True},
            labels={"Label": "", "mean": "Attrition Rate", "count": "Headcount"},
            color="mean",
            color_continuous_scale=["#99F6E4", AMBER, RED],
        )
        fig_sat.update_yaxes(tickformat=".0%")
        fig_sat.update_traces(textposition="outside")
        fig_sat.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig_sat, 300), width="stretch")


# =============================================================================
# TAB 2 — INDIVIDUAL EMPLOYEE ASSESSMENT
# =============================================================================
def _sync_simulator(profile: dict) -> None:
    st.session_state["sim_ot"] = profile["OverTime"]
    st.session_state["sim_travel"] = profile["BusinessTravel"]
    st.session_state["sim_income"] = int(profile["MonthlyIncome"])
    st.session_state["sim_jsat"] = int(profile["JobSatisfaction"])
    st.session_state["sim_wlb"] = int(profile["WorkLifeBalance"])
    st.session_state["sim_env"] = int(profile["EnvironmentSatisfaction"])
    st.session_state["sim_stock"] = int(profile["StockOptionLevel"])


def _apply_profile(profile: dict) -> None:
    for col, val in profile.items():
        st.session_state[f"inp_{col}"] = val
    st.session_state["assessed_values"] = dict(profile)
    _sync_simulator(profile)


if "inp_Age" not in st.session_state:
    _apply_profile(get_median_profile())

with tab_single:
    st.markdown("#### Quick-Start Profile")
    st.markdown(
        '<p class="section-sub">Load a realistic preset or an existing employee from HR.csv, then adjust any detail below.</p>',
        unsafe_allow_html=True,
    )

    pcols = st.columns(4)
    preset_items = list(PRESETS.items())
    for idx, (label, (desc, prof)) in enumerate(preset_items):
        short_lbl = label.split("·")[-1].strip() if "·" in label else label.split("(")[0].strip()
        if pcols[idx].button(short_lbl, help=desc, width="stretch", key=f"preset_{idx}"):
            _apply_profile(prof)
            st.rerun()

    emp_row1, emp_row2, _ = st.columns([1.4, 1.0, 2.6])
    emp_ids = sorted(data["EmployeeNumber"].tolist())
    chosen_emp = emp_row1.selectbox(
        "Or load employee by ID",
        options=emp_ids,
        index=0,
        format_func=lambda eid: f"Employee #{eid}",
        label_visibility="collapsed",
    )
    if emp_row2.button("Load employee", key="load_emp_btn", width="stretch"):
        _apply_profile(get_employee_profile(int(chosen_emp)))
        st.rerun()

    def render_field(container, col_name: str):
        s = X_all[col_name]
        lbl = FIELD_LABELS.get(col_name, col_name)
        key = f"inp_{col_name}"

        if col_name == "MonthlyIncome":
            val = container.number_input(
                lbl,
                min_value=int(s.min()),
                max_value=int(s.max()),
                step=250,
                key=key,
                help="Gross monthly salary in USD",
            )
            cur_role = st.session_state.get("inp_JobRole", X_all["JobRole"].mode().iloc[0])
            role_med = role_medians.get(cur_role, 0)
            if role_med:
                container.caption(f"Median for {cur_role}: **${role_med:,.0f}/mo**")
            return val

        if s.dtype.kind not in "iu" or col_name in SCALE_LABELS or s.nunique() <= 5:
            options = sorted(s.unique().tolist())
            return container.selectbox(
                lbl,
                options=options,
                format_func=lambda v, c=col_name: fmt_option(c, v),
                key=key,
            )

        return container.number_input(
            lbl,
            min_value=int(s.min()),
            max_value=int(s.max()),
            step=1,
            key=key,
        )

    with st.form("employee_form"):
        st.markdown("##### Top Risk Drivers")
        grid_core = st.columns(3)
        values: dict = {}
        for i, col in enumerate(CORE_DRIVER_FIELDS):
            values[col] = render_field(grid_core[i % 3], col)

        st.markdown("##### Wellbeing, Growth & Manager Context")
        grid_well = st.columns(3)
        for i, col in enumerate(WELLBEING_FIELDS):
            values[col] = render_field(grid_well[i % 3], col)

        with st.expander("Additional profile details (lower model weight)", expanded=False):
            grid_adv = st.columns(3)
            for i, col in enumerate(ADVANCED_FIELDS):
                values[col] = render_field(grid_adv[i % 3], col)

        submitted = st.form_submit_button(
            "Assess attrition risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        st.session_state["assessed_values"] = dict(values)
        _sync_simulator(values)

    active_values = st.session_state.get("assessed_values")
    if active_values:
        prob = float(predict_proba(pd.DataFrame([active_values]))[0])
        tier_label, tier_css, tier_color = risk_tier(prob, threshold)
        flagged = prob >= threshold
        cur_role = active_values["JobRole"]
        role_avg = role_attrition_rates.get(cur_role, company_attrition_rate)
        vs_company = prob / company_attrition_rate if company_attrition_rate else 1.0

        st.divider()
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:8px;">'
            f'<h3 style="margin:0;color:{SLATE};">Assessment Result</h3>'
            f'<span class="risk-badge {tier_css}">{tier_label}</span>'
            f'<span style="color:{SLATE_MUTED};font-size:0.9rem;">'
            f'{"Flagged for a retention conversation" if flagged else "Below current flagging threshold"} '
            f'(threshold: {threshold:.0%})</span></div>',
            unsafe_allow_html=True,
        )

        res_left, res_right = st.columns([1.05, 1.35])

        with res_left:
            high_cut = max(threshold, 0.45) * 100
            mod_cut = max(0.20, max(threshold, 0.45) * 0.5) * 100
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "valueformat": ".1f", "font": {"size": 42, "color": tier_color}},
                    gauge={
                        "axis": {"range": [0, 100], "ticksuffix": "%"},
                        "bar": {"color": tier_color, "thickness": 0.28},
                        "bgcolor": "#F1F5F9",
                        "steps": [
                            {"range": [0, mod_cut], "color": "#DCFCE7"},
                            {"range": [mod_cut, high_cut], "color": "#FEF3C7"},
                            {"range": [high_cut, 100], "color": "#FEE2E2"},
                        ],
                        "threshold": {
                            "line": {"color": SLATE, "width": 4},
                            "thickness": 0.85,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            gauge.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=8), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(gauge, width="stretch")

            mc1, mc2 = st.columns(2)
            mc1.metric(
                "vs Company Avg",
                f"{vs_company:.1f}×",
                f"{(prob - company_attrition_rate) * 100:+.1f} pts vs {company_attrition_rate:.1%}",
                delta_color="inverse",
            )
            mc2.metric(
                f"vs {cur_role.split()[0]} Avg",
                f"{(prob - role_avg) * 100:+.1f} pts",
                f"Role avg: {role_avg:.1%}",
                delta_color="inverse",
            )

        with res_right:
            drivers_df = compute_local_drivers(active_values, X_all, features, predict_proba, top_n=9)
            if len(drivers_df):
                drivers_df["Color"] = drivers_df["ImpactPts"].apply(lambda v: "Raises risk" if v > 0 else "Lowers risk")
                drivers_df["Desc"] = drivers_df.apply(
                    lambda r: f"{r['Label']} ({r['Current']} vs {r['Baseline']})", axis=1
                )
                fig_drv = px.bar(
                    drivers_df,
                    x="ImpactPts",
                    y="Desc",
                    orientation="h",
                    color="Color",
                    title="What's Driving This Score (vs Typical Employee)",
                    labels={"ImpactPts": "Impact (percentage points)", "Desc": "", "Color": ""},
                    color_discrete_map={"Raises risk": RED, "Lowers risk": TEAL},
                    text=drivers_df["ImpactPts"].map(lambda v: f"{v:+.1f} pts"),
                )
                fig_drv.add_vline(x=0, line_color=SLATE, line_width=1.2)
                fig_drv.update_traces(textposition="outside")
                fig_drv.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                st.plotly_chart(style_fig(fig_drv, 355), width="stretch")
                st.caption(
                    "Calculated by comparing each field against the company baseline while holding all other "
                    "inputs constant. Positive values push this employee's predicted risk upward."
                )
            else:
                st.info("This profile matches the company baseline across key drivers.")

        # Supportive Action Plan + What-If Simulator
        act_col, sim_col = st.columns([1.05, 1.2])

        with act_col:
            st.markdown("#### Suggested Supportive Actions")
            recs = build_recommendations(active_values, data, prob, threshold)
            for rec in recs:
                cls = rec["priority"] if rec["priority"] in ("urgent", "watch") else ""
                st.markdown(
                    f'<div class="action-card {cls}">'
                    f'<div class="action-title">{rec["title"]}</div>'
                    f'<div class="action-body">{rec["body"]}</div></div>',
                    unsafe_allow_html=True,
                )

        with sim_col:
            st.markdown("#### What-If Retention Simulator")
            st.caption("Test how targeted workplace changes shift this employee's predicted risk.")
            with st.container(border=True):
                sc1, sc2 = st.columns(2)
                sim_vals = dict(active_values)
                sim_vals["OverTime"] = sc1.radio(
                    "Works Overtime",
                    options=["No", "Yes"],
                    horizontal=True,
                    key="sim_ot",
                )
                sim_vals["BusinessTravel"] = sc2.selectbox(
                    "Business Travel",
                    options=["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
                    format_func=lambda v: fmt_option("BusinessTravel", v),
                    key="sim_travel",
                )
                sim_vals["MonthlyIncome"] = st.slider(
                    "Monthly Income ($)",
                    min_value=int(X_all["MonthlyIncome"].min()),
                    max_value=int(X_all["MonthlyIncome"].max()),
                    step=250,
                    key="sim_income",
                )
                sc3, sc4 = st.columns(2)
                sim_vals["JobSatisfaction"] = sc3.select_slider(
                    "Job Satisfaction",
                    options=[1, 2, 3, 4],
                    format_func=lambda v: fmt_option("JobSatisfaction", v).split("· ")[-1],
                    key="sim_jsat",
                )
                sim_vals["WorkLifeBalance"] = sc4.select_slider(
                    "Work-Life Balance",
                    options=[1, 2, 3, 4],
                    format_func=lambda v: fmt_option("WorkLifeBalance", v).split("· ")[-1],
                    key="sim_wlb",
                )
                sc5, sc6 = st.columns(2)
                sim_vals["EnvironmentSatisfaction"] = sc5.select_slider(
                    "Environment Satisfaction",
                    options=[1, 2, 3, 4],
                    format_func=lambda v: fmt_option("EnvironmentSatisfaction", v).split("· ")[-1],
                    key="sim_env",
                )
                sim_vals["StockOptionLevel"] = sc6.select_slider(
                    "Stock Option Level",
                    options=[0, 1, 2, 3],
                    format_func=lambda v: fmt_option("StockOptionLevel", v).split("· ")[-1],
                    key="sim_stock",
                )

                sim_prob = float(predict_proba(pd.DataFrame([sim_vals]))[0])
                diff_pts = (sim_prob - prob) * 100
                sim_tier, _, sim_color = risk_tier(sim_prob, threshold)

                sm1, sm2 = st.columns(2)
                sm1.metric("Current Risk", f"{prob:.1%}", tier_label)
                sm2.metric(
                    "Simulated Risk",
                    f"{sim_prob:.1%}",
                    f"{diff_pts:+.1f} pts ({sim_tier})",
                    delta_color="inverse",
                )

                fig_sim = go.Figure(
                    go.Bar(
                        x=[prob * 100, sim_prob * 100],
                        y=["Current", "Simulated"],
                        orientation="h",
                        marker_color=[tier_color, sim_color],
                        text=[f"{prob:.1%}", f"{sim_prob:.1%}"],
                        textposition="auto",
                    )
                )
                fig_sim.add_vline(x=threshold * 100, line_dash="dash", line_color=SLATE)
                fig_sim.update_xaxes(range=[0, 100], ticksuffix="%")
                st.plotly_chart(style_fig(fig_sim, 150), width="stretch")


# =============================================================================
# TAB 3 — TEAM RISK SCAN (BATCH SCORING)
# =============================================================================
with tab_batch:
    st.markdown("#### Score a Team or Department")
    st.markdown(
        '<p class="section-sub">Upload a CSV matching HR.csv columns, or run an instant demo on 40 sample employees.</p>',
        unsafe_allow_html=True,
    )

    b1, b2, b3 = st.columns([2.2, 1.1, 1.1])
    uploaded = b1.file_uploader("Upload employee CSV", type="csv", label_visibility="collapsed")
    use_demo = b2.button("Try 40-employee demo", width="stretch", type="secondary")
    template_csv = data.drop(columns=["Attrition"]).head(5).to_csv(index=False)
    b3.download_button(
        "Download CSV template",
        template_csv,
        "hr_batch_template.csv",
        "text/csv",
        width="stretch",
    )

    if use_demo:
        st.session_state["batch_df"] = data.sample(40, random_state=7).reset_index(drop=True)
        st.session_state["batch_source"] = "Demo sample (40 employees from HR.csv)"
    elif uploaded is not None:
        try:
            st.session_state["batch_df"] = pd.read_csv(uploaded, encoding="utf-8-sig")
            st.session_state["batch_source"] = f"Uploaded file: {uploaded.name}"
        except Exception as err:
            st.error(f"Could not read CSV file: {err}")

    batch_df = st.session_state.get("batch_df")
    if batch_df is not None:
        try:
            scored = batch_df.copy()
            probs = predict_proba(scored)
            scored["AttritionProbability"] = probs
            scored["RiskPct"] = (probs * 100).round(1)
            scored["RiskTier"] = [risk_tier(p, threshold)[0] for p in probs]
            scored["Flagged"] = np.where(probs >= threshold, "Yes", "No")
            scored["PrimarySignal"] = scored.apply(lambda r: quick_risk_signal(r, role_medians), axis=1)
        except (KeyError, ValueError) as err:
            st.error(
                f"Could not score this file. Please ensure all columns match `HR.csv` (see template). Details: {err}"
            )
        else:
            st.caption(f"Source: **{st.session_state.get('batch_source', '')}**")
            high_n = int((scored["RiskTier"] == "High Risk").sum())
            mod_n = int((scored["RiskTier"] == "Moderate Risk").sum())
            low_n = int((scored["RiskTier"] == "Low Risk").sum())

            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.metric("Employees Scored", len(scored))
            bm2.metric("High Risk", high_n, f"{high_n / len(scored):.0%} of group")
            bm3.metric("Moderate Risk", mod_n, f"{mod_n / len(scored):.0%} of group")
            bm4.metric("Avg Predicted Risk", f"{probs.mean():.1%}", f"Flagged: {int((probs >= threshold).sum())}")

            bc1, bc2 = st.columns(2)
            with bc1:
                tier_counts = (
                    scored["RiskTier"]
                    .value_counts()
                    .reindex(["High Risk", "Moderate Risk", "Low Risk"], fill_value=0)
                    .reset_index()
                )
                tier_counts.columns = ["RiskTier", "Count"]
                fig_tc = px.bar(
                    tier_counts,
                    x="RiskTier",
                    y="Count",
                    color="RiskTier",
                    text="Count",
                    title="Risk Tier Breakdown",
                    color_discrete_map={"High Risk": RED, "Moderate Risk": AMBER, "Low Risk": TEAL},
                )
                fig_tc.update_traces(textposition="outside")
                fig_tc.update_layout(showlegend=False)
                st.plotly_chart(style_fig(fig_tc, 290), width="stretch")

            with bc2:
                dept_risk = (
                    scored.groupby("Department")["AttritionProbability"]
                    .mean()
                    .sort_values(ascending=True)
                    .reset_index()
                )
                fig_dr = px.bar(
                    dept_risk,
                    x="AttritionProbability",
                    y="Department",
                    orientation="h",
                    title="Average Predicted Risk by Department",
                    text=dept_risk["AttritionProbability"].map(lambda v: f"{v:.1%}"),
                    labels={"AttritionProbability": "Avg Risk", "Department": ""},
                    color_discrete_sequence=[TEAL],
                )
                fig_dr.update_xaxes(tickformat=".0%", range=[0, max(0.5, dept_risk["AttritionProbability"].max() * 1.25)])
                fig_dr.update_traces(textposition="outside")
                st.plotly_chart(style_fig(fig_dr, 290), width="stretch")

            # Filter controls for table
            tf1, tf2, tf3 = st.columns([1.4, 1.4, 1.6])
            tier_pick = tf1.multiselect(
                "Filter risk tier",
                options=["High Risk", "Moderate Risk", "Low Risk"],
                default=["High Risk", "Moderate Risk", "Low Risk"],
            )
            dept_pick = tf2.multiselect(
                "Filter department",
                options=sorted(scored["Department"].unique().tolist()),
                default=sorted(scored["Department"].unique().tolist()),
            )
            role_search = tf3.text_input("Search job role or signal", placeholder="e.g. Sales, Overtime")

            filtered = scored[
                scored["RiskTier"].isin(tier_pick) & scored["Department"].isin(dept_pick)
            ].copy()
            if role_search.strip():
                q = role_search.strip().lower()
                filtered = filtered[
                    filtered["JobRole"].str.lower().str.contains(q)
                    | filtered["PrimarySignal"].str.lower().str.contains(q)
                ]
            filtered = filtered.sort_values("AttritionProbability", ascending=False)

            display_cols = []
            if "EmployeeNumber" in filtered.columns:
                display_cols.append("EmployeeNumber")
            display_cols += [
                "RiskPct",
                "RiskTier",
                "Flagged",
                "PrimarySignal",
                "Department",
                "JobRole",
                "OverTime",
                "MonthlyIncome",
                "YearsAtCompany",
            ]
            st.dataframe(
                filtered[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "EmployeeNumber": st.column_config.NumberColumn("Emp #", format="%d"),
                    "RiskPct": st.column_config.ProgressColumn(
                        "Attrition Risk",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                    ),
                    "RiskTier": st.column_config.TextColumn("Risk Tier"),
                    "PrimarySignal": st.column_config.TextColumn("Key Signal"),
                    "MonthlyIncome": st.column_config.NumberColumn("Monthly Pay", format="$%d"),
                    "YearsAtCompany": st.column_config.NumberColumn("Tenure (yrs)", format="%d"),
                },
            )

            dl_cols = [c for c in scored.columns if c not in ("RiskPct",)]
            st.download_button(
                "Download scored report (CSV)",
                filtered[dl_cols].to_csv(index=False),
                "hr_attrition_risk_report.csv",
                "text/csv",
                type="primary",
            )
    else:
        st.info("Upload a CSV or click **Try 40-employee demo** to see prioritized team risk results.")


# =============================================================================
# TAB 4 — MODEL TRANSPARENCY
# =============================================================================
with tab_model:
    pred_bin = test_probs >= threshold
    acc = accuracy_score(y_test, pred_bin)
    prec = precision_score(y_test, pred_bin, zero_division=0)
    rec = recall_score(y_test, pred_bin, zero_division=0)
    f1 = f1_score(y_test, pred_bin, zero_division=0)
    auc = roc_auc_score(y_test, test_probs)
    stay_base = 1 - float(y_test.mean())

    st.markdown(
        f"""
        <div class="insight-strip">
          <strong>Why accuracy alone isn't enough:</strong>
          On the held-out test set ({len(y_test)} employees), simply predicting <em>"everyone stays"</em>
          would already score <strong>{stay_base:.1%}</strong> accuracy while catching <strong>0%</strong> of leavers.
          Use <strong>Recall</strong>, <strong>Precision</strong>, and <strong>ROC AUC</strong> — and adjust the
          sidebar threshold to match your HR team's capacity for check-ins.
        </div>
        """,
        unsafe_allow_html=True,
    )

    mm1, mm2, mm3, mm4, mm5 = st.columns(5)
    mm1.metric("Accuracy", f"{acc:.1%}", f"Baseline: {stay_base:.1%}")
    mm2.metric("Precision", f"{prec:.1%}", "Flagged who actually left")
    mm3.metric("Recall", f"{rec:.1%}", "Actual leavers caught")
    mm4.metric("F1 Score", f"{f1:.1%}", "Balance of P & R")
    mm5.metric("ROC AUC", f"{auc:.1%}", "Ranking quality")

    # Threshold curve + ROC
    t1, t2 = st.columns(2)
    with t1:
        ts = np.arange(0.10, 0.91, 0.02)
        curve_df = pd.DataFrame(
            {
                "Threshold": ts,
                "Precision": [precision_score(y_test, test_probs >= t, zero_division=0) for t in ts],
                "Recall": [recall_score(y_test, test_probs >= t, zero_division=0) for t in ts],
                "F1": [f1_score(y_test, test_probs >= t, zero_division=0) for t in ts],
                "Flagged %": [(test_probs >= t).mean() for t in ts],
            }
        )
        curve_long = curve_df.melt("Threshold", var_name="Metric", value_name="Score")
        fig_th = px.line(
            curve_long,
            x="Threshold",
            y="Score",
            color="Metric",
            title="How the Decision Threshold Shifts Trade-offs",
            color_discrete_map={"Precision": TEAL, "Recall": RED, "F1": SLATE, "Flagged %": AMBER},
        )
        fig_th.add_vline(
            x=threshold,
            line_dash="dash",
            line_color=SLATE,
            annotation_text=f"Current: {threshold:.0%}",
            annotation_position="top right",
        )
        fig_th.update_xaxes(tickformat=".0%")
        fig_th.update_yaxes(tickformat=".0%", range=[0, 1.02])
        fig_th.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(style_fig(fig_th, 340), width="stretch")

    with t2:
        fpr, tpr, _ = roc_curve(y_test, test_probs)
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"Gradient Boosting (AUC {auc:.3f})",
                line=dict(color=TEAL, width=3),
                fill="tozeroy",
                fillcolor="rgba(15,118,110,0.10)",
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random guess",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_roc.update_layout(
            title="ROC Curve (Ranking Separation)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(style_fig(fig_roc, 340), width="stretch")

    # Confusion Matrix + Calibration
    t3, t4 = st.columns(2)
    with t3:
        cm_mat = confusion_matrix(y_test, pred_bin)
        fig_cm = px.imshow(
            cm_mat,
            text_auto=True,
            x=["Predicted: Stay", "Predicted: Leave"],
            y=["Actual: Stay", "Actual: Leave"],
            color_continuous_scale=["#F0FDFA", TEAL, SLATE],
            title=f"Confusion Matrix (at {threshold:.0%} threshold)",
        )
        fig_cm.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig_cm, 310), width="stretch")
        tn, fp, fn, tp = cm_mat.ravel()
        st.caption(f"Caught **{tp}** leavers · Missed **{fn}** leavers · **{fp}** false alarms · **{tn}** correctly cleared.")

    with t4:
        cal = pd.DataFrame({"prob": test_probs, "actual": y_test.values})
        cal["Band"] = pd.cut(
            cal["prob"],
            bins=[0, 0.2, 0.4, 0.6, 1.0],
            labels=["0–20%", "20–40%", "40–60%", "60–100%"],
            include_lowest=True,
        )
        cal_df = cal.groupby("Band", observed=False)["actual"].agg(["mean", "count"]).reset_index()
        fig_cal = px.bar(
            cal_df,
            x="Band",
            y="mean",
            text=cal_df["mean"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "—"),
            hover_data={"count": True},
            title="Actual Attrition Rate by Predicted Risk Band",
            labels={"Band": "Predicted Probability Band", "mean": "Actual Leave Rate", "count": "Employees"},
            color_discrete_sequence=[TEAL],
        )
        fig_cal.update_yaxes(tickformat=".0%", range=[0, 1.05])
        fig_cal.update_traces(textposition="outside")
        st.plotly_chart(style_fig(fig_cal, 310), width="stretch")
        st.caption("Higher predicted risk bands correspond to substantially higher actual departure rates.")

    # Feature importance
    st.markdown("#### What the Model Relies On Most")
    imp_mode = st.radio(
        "View mode",
        ["Grouped by HR factor (30)", "Individual encoded features (top 15)"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if imp_mode.startswith("Grouped"):
        imp_df = grouped_feature_importance(pre, model).head(15).sort_values("Importance", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Label",
            orientation="h",
            title="Top 15 HR Factors (Combined Importance)",
            text=imp_df["Importance"].map(lambda v: f"{v:.1%}"),
            labels={"Importance": "Relative Importance", "Label": ""},
            color_discrete_sequence=[TEAL],
        )
    else:
        raw_names = [n.split("__")[1] for n in pre.get_feature_names_out()]
        imp_df = (
            pd.DataFrame({"Label": raw_names, "Importance": model.feature_importances_})
            .nlargest(15, "Importance")
            .sort_values("Importance", ascending=True)
        )
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Label",
            orientation="h",
            title="Top 15 Encoded Model Features",
            text=imp_df["Importance"].map(lambda v: f"{v:.1%}"),
            labels={"Importance": "Relative Importance", "Label": ""},
            color_discrete_sequence=[SLATE],
        )
    fig_imp.update_xaxes(tickformat=".0%")
    fig_imp.update_traces(textposition="outside")
    st.plotly_chart(style_fig(fig_imp, 430), width="stretch")

    with st.expander("Fairness & Group Performance Check"):
        st.caption(
            "Review how predicted flagging rates and actual attrition differ across groups on the test set."
        )
        fair_rows = []
        test_meta = data.loc[X_test.index].copy()
        test_meta["pred"] = pred_bin
        test_meta["actual"] = y_test.values
        for group_col in ["Gender", "Department"]:
            for gval, gdf in test_meta.groupby(group_col):
                fair_rows.append(
                    {
                        "Group Type": group_col,
                        "Group": gval,
                        "Count": len(gdf),
                        "Actual Attrition": f"{gdf['actual'].mean():.1%}",
                        "Flagged Rate": f"{gdf['pred'].mean():.1%}",
                        "Recall": f"{recall_score(gdf['actual'], gdf['pred'], zero_division=0):.1%}",
                    }
                )
        st.dataframe(pd.DataFrame(fair_rows), width="stretch", hide_index=True)
