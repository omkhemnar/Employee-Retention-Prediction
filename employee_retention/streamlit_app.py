import streamlit as st
import pandas as pd
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go
from utils import (
    calculate_risk_score, get_risk_category, get_risk_color,
    generate_recommendations, get_top_contributing_factors, factor_direction_label,
    save_prediction_to_history, load_prediction_history, get_risk_trend,
    generate_analytics_insights, what_if_predict
)

st.set_page_config(
    page_title="Employee Retention AI",
    layout="wide",
    page_icon="🧠",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# Custom CSS injection
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@400;500&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1,h2,h3,h4 { font-family: 'Space Grotesk', sans-serif !important; }
    .stApp { background: #0e0e0e; }
    section[data-testid="stSidebar"] { background: #131313 !important; border-right: 1px solid rgba(255,255,255,0.05); }
    .metric-card { background: rgba(38,38,38,0.5); border: 0.5px solid rgba(173,170,170,0.12); border-radius: 1rem; padding: 1.25rem; }
    .risk-high   { color: #ff716c !important; }
    .risk-medium { color: #ac89ff !important; }
    .risk-low    { color: #b1ffce !important; }
    div[data-testid="stAlert"] { border-radius: 1rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Resource Loading
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_resources():
    with open('model.pkl',  'rb') as f: model_data = pickle.load(f)
    with open('scaler.pkl', 'rb') as f: scaler     = pickle.load(f)
    with open('kmeans.pkl', 'rb') as f: kmeans     = pickle.load(f)
    pipeline = None
    if os.path.exists('pipeline.pkl'):
        with open('pipeline.pkl', 'rb') as f: pipeline = pickle.load(f)
    eda_df = pd.read_csv("eda_dataset.csv") if os.path.exists("eda_dataset.csv") else pd.DataFrame()
    return model_data, scaler, kmeans, pipeline, eda_df

try:
    model_data, scaler, kmeans, pipeline, eda_df = load_resources()
    model         = model_data['model']
    feature_names = model_data['feature_names']
    metrics       = model_data.get('metrics', {})
except FileNotFoundError:
    st.error("⚠️ Model artefacts missing. Run `python train_model.py` first.")
    st.stop()

CLUSTER_LABELS = {0: "Stable Veterans", 1: "High-Flight-Risk", 2: "New Hires", 3: "Overworked Performers"}

# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Synthetic Oracle")
    st.caption("AI Probability Engine v5.0")
    st.divider()
    if metrics:
        st.markdown("**Model Performance**")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy",  f"{metrics.get('accuracy',0):.1%}")
        c2.metric("F1 Score",  f"{metrics.get('f1_score',0):.3f}")
        st.metric("ROC-AUC",   f"{metrics.get('roc_auc',0):.3f}")
        st.divider()

    history_df = load_prediction_history()
    trend      = get_risk_trend(history_df)
    st.markdown(f"**Portfolio Trend:** `{trend}`")
    st.caption(f"Total analyses: {len(history_df)}")

# ─────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────
tab_predict, tab_whatif, tab_analytics, tab_history = st.tabs([
    "🎯 Predict & Explain",
    "🔬 What-If Simulator",
    "📊 Analytics Dashboard",
    "🕐 Prediction History"
])

# ═══════════════════════════════════════════════════════════
# TAB 1 — PREDICT & EXPLAIN
# ═══════════════════════════════════════════════════════════
with tab_predict:
    col_form, col_result = st.columns([1, 2], gap="large")

    with col_form:
        st.subheader("Employee Profile")
        with st.form("predict_form"):
            age     = st.number_input("Age", 18, 70, 30)
            income  = st.number_input("Monthly Income ($)", 1000, 99999, 5000, 500)
            job_sat = st.slider("Job Satisfaction", 1, 4, 3,
                                help="1=Low, 2=Medium, 3=High, 4=Very High")
            wlb     = st.slider("Work-Life Balance", 1, 4, 3,
                                help="1=Bad, 2=Good, 3=Better, 4=Best")
            perf    = st.slider("Performance Rating", 1, 4, 3)
            tenure  = st.number_input("Years at Company", 0, 40, 5)
            promo_gap = st.number_input("Years Since Last Promotion", 0, 20, 1)
            hours   = st.slider("Work Hours / Day", 4.0, 16.0, 8.0, 0.5)
            submitted = st.form_submit_button("🚀 Analyze Employee", use_container_width=True)

    with col_result:
        if submitted:
            input_data = {
                'Age': age, 'MonthlyIncome': income,
                'JobSatisfaction': job_sat, 'WorkLifeBalance': wlb,
                'YearsAtCompany': tenure, 'YearsSinceLastPromotion': promo_gap,
                'PerformanceRating': perf, 'WorkHoursPerDay': hours
            }
            input_df     = pd.DataFrame([input_data], columns=feature_names)
            input_scaled = scaler.transform(input_df)
            scaled_df    = pd.DataFrame(input_scaled, columns=feature_names)

            prediction = model.predict(scaled_df)[0]
            prob       = model.predict_proba(scaled_df)[0]
            leave_prob = float(prob[1])
            risk_score = calculate_risk_score(leave_prob)
            risk_cat   = get_risk_category(risk_score)
            cluster    = int(kmeans.predict(input_scaled)[0])
            segment    = CLUSTER_LABELS.get(cluster, f"Segment {cluster}")

            result_data = {
                'status':        ("High Risk – Likely to Leave" if prediction == 1 else "Low Risk – Likely to Stay"),
                'risk_score':    risk_score,
                'risk_category': risk_cat,
                'leave_prob':    round(leave_prob * 100, 1),
                'segment':       segment,
                'is_high_risk':  risk_score > 70,
                'recommendations': generate_recommendations(input_data),
                'factors':       [],
            }
            save_prediction_to_history(input_data, result_data)

            # ── Alert Banner ──
            if risk_score > 70:
                st.error(f"⚠️ **HIGH RISK EMPLOYEE — IMMEDIATE ACTION REQUIRED**\n\n"
                         f"Risk Score: **{risk_score}/100**  |  Probability of leaving: **{leave_prob*100:.1f}%**")
            elif risk_score > 40:
                st.warning(f"⚠️ **MEDIUM RISK** — Monitor closely. Risk Score: **{risk_score}/100**")
            else:
                st.success(f"✅ **LOW RISK** — Employee appears stable. Risk Score: **{risk_score}/100**")

            # ── Metrics Row ──
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Risk Score",    f"{risk_score}/100")
            m2.metric("Probability",   f"{leave_prob*100:.1f}%")
            m3.metric("Risk Category", risk_cat)
            m4.metric("Segment",       segment)

            # ── Risk Gauge ──
            fig_gauge = go.Figure(go.Indicator(
                mode  = "gauge+number",
                value = risk_score,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title  = {'text': "Attrition Risk Score", 'font': {'color': '#adaaaa', 'size': 13}},
                number = {'font': {'color': 'white', 'size': 36}},
                gauge  = {
                    'axis': {'range': [0, 100], 'tickcolor': '#494847', 'tickfont': {'color': '#adaaaa'}},
                    'bar':  {'color': "#ff716c" if risk_score > 70 else "#ac89ff" if risk_score > 40 else "#b1ffce"},
                    'bgcolor': '#131313',
                    'steps': [
                        {'range': [0,  40], 'color': 'rgba(177,255,206,0.08)'},
                        {'range': [40, 70], 'color': 'rgba(172,137,255,0.08)'},
                        {'range': [70,100], 'color': 'rgba(255,113,108,0.12)'},
                    ],
                    'threshold': {'line': {'color': 'white', 'width': 2}, 'thickness': 0.75, 'value': risk_score}
                }
            ))
            fig_gauge.update_layout(
                height=220, paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=20, r=20, t=40, b=10),
                font={'color': 'white'}
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            st.divider()

            # ── Top Factors (XAI) ──
            st.subheader("🔍 Why did the AI predict this?")
            top_factors = get_top_contributing_factors(model, scaled_df)
            for feat, impact, _ in top_factors:
                actual = input_data[feat]
                direction = factor_direction_label(impact)
                color = "🔴" if impact > 0 else "🟢"
                st.markdown(f"{color} **{feat}** (value: `{actual}`) → *{direction}*")

            st.divider()

            # ── Recommendations ──
            st.subheader("💡 AI HR Recommendations")
            recs = generate_recommendations(input_data)
            for rec in recs:
                st.info(rec)
        else:
            st.info("👈 Fill in the Employee Profile and click **Analyze Employee** to run the AI prediction.")

# ═══════════════════════════════════════════════════════════
# TAB 2 — WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════
with tab_whatif:
    st.subheader("🔬 What-If Scenario Simulator")
    st.markdown("Adjust parameters to see how specific HR interventions would change the attrition risk.")

    if not pipeline:
        st.warning("⚠️ `pipeline.pkl` not found. Re-run `python train_model.py` to enable What-If analysis.")
    else:
        wi_col1, wi_col2 = st.columns(2)
        with wi_col1:
            st.markdown("**Original Employee Profile**")
            wi_age     = st.number_input("Age",               18, 70,    30, key="wi_age")
            wi_income  = st.number_input("Monthly Income ($)", 1000, 99999, 5000, 500, key="wi_income")
            wi_jobsat  = st.slider("Job Satisfaction",         1, 4, 3, key="wi_js")
            wi_wlb     = st.slider("Work-Life Balance",        1, 4, 3, key="wi_wlb")
            wi_perf    = st.slider("Performance Rating",       1, 4, 3, key="wi_perf")
            wi_tenure  = st.number_input("Years at Company",   0, 40, 5, key="wi_ten")
            wi_promo   = st.number_input("Years Since Promo",  0, 20, 1, key="wi_pro")
            wi_hours   = st.slider("Work Hours / Day",         4.0, 16.0, 8.0, 0.5, key="wi_hrs")

        with wi_col2:
            st.markdown("**Simulated HR Intervention**")
            sim_income = st.number_input("Simulated Income ($)",     1000, 99999, 5000, 500, key="sim_inc")
            sim_jobsat = st.slider("Simulated Job Satisfaction",     1, 4,  3, key="sim_js")
            sim_wlb    = st.slider("Simulated Work-Life Balance",    1, 4,  3, key="sim_wlb")
            sim_promo  = st.number_input("Simulated Promo Gap (yrs)",0, 20,  1, key="sim_pro")
            sim_hours  = st.slider("Simulated Work Hours / Day",     4.0, 16.0, 8.0, 0.5, key="sim_hrs")

        if st.button("▶ Run What-If Analysis", use_container_width=True):
            original_inputs = {
                'Age': wi_age, 'MonthlyIncome': wi_income,
                'JobSatisfaction': wi_jobsat, 'WorkLifeBalance': wi_wlb,
                'YearsAtCompany': wi_tenure, 'YearsSinceLastPromotion': wi_promo,
                'PerformanceRating': wi_perf, 'WorkHoursPerDay': wi_hours
            }
            modified_inputs = {
                'Age': wi_age, 'MonthlyIncome': sim_income,
                'JobSatisfaction': sim_jobsat, 'WorkLifeBalance': sim_wlb,
                'YearsAtCompany': wi_tenure, 'YearsSinceLastPromotion': sim_promo,
                'PerformanceRating': wi_perf, 'WorkHoursPerDay': sim_hours
            }
            wi_result = what_if_predict(original_inputs, modified_inputs, pipeline, feature_names)

            r1, r2, r3 = st.columns(3)
            r1.metric("Original Risk Score",   wi_result['original_score'],
                      delta=None, help=wi_result['original_category'])
            r2.metric("Simulated Risk Score",  wi_result['new_score'],
                      delta=wi_result['delta'],
                      delta_color="inverse",
                      help=wi_result['new_category'])
            r3.metric("Delta",                 f"{'+' if wi_result['delta']>0 else ''}{wi_result['delta']}",
                      help=wi_result['delta_direction'])

            direction = wi_result['delta_direction']
            if direction == 'improved':
                st.success(f"✅ This intervention **reduces** risk from **{wi_result['original_category']}** → **{wi_result['new_category']}**. Recommend applying these changes.")
            elif direction == 'worsened':
                st.error(f"❌ This change **worsens** risk from **{wi_result['original_category']}** → **{wi_result['new_category']}**. Avoid this scenario.")
            else:
                st.info("→ No significant change in risk level with these parameters.")

# ═══════════════════════════════════════════════════════════
# TAB 3 — ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════════
with tab_analytics:
    st.subheader("📊 HR Analytics Dashboard")

    if eda_df.empty:
        st.warning("EDA dataset not found. Run `python train_model.py` to generate analytics data.")
    else:
        df = eda_df.copy()
        df['_left'] = df['Attrition'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

        # KPI row
        total      = len(df)
        attr_rate  = df['_left'].mean() * 100
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Employees",  total)
        k2.metric("Attrition Rate",   f"{attr_rate:.1f}%",
                  delta="⚠ Above avg" if attr_rate > 13 else "✓ Normal",
                  delta_color="inverse" if attr_rate > 13 else "normal")
        k3.metric("Employees Left",   int(df['_left'].sum()))
        k4.metric("Employees Stayed", total - int(df['_left'].sum()))

        # ── AI Insights ──────────────────────────────────────
        st.divider()
        st.markdown("**🤖 AI-Generated Insights**")
        insights = generate_analytics_insights(df)
        for ins in insights:
            st.info(ins)

        st.divider()

        # ── Charts ──────────────────────────────────────────
        col_a, col_b = st.columns(2)

        with col_a:
            # Attrition Rate by Salary Bracket
            df['SalaryBracket'] = pd.cut(
                df['MonthlyIncome'],
                bins=[0, 3000, 6000, 10000, 25000],
                labels=['<$3K', '$3K-$6K', '$6K-$10K', '>$10K']
            )
            sal_attr = df.groupby('SalaryBracket', observed=True)['_left'].mean().reset_index()
            sal_attr.columns = ['Salary Bracket', 'Attrition Rate']
            sal_attr['Attrition Rate'] = (sal_attr['Attrition Rate'] * 100).round(1)
            fig_sal = px.bar(
                sal_attr, x='Salary Bracket', y='Attrition Rate',
                title='Attrition Rate by Salary Bracket',
                color='Attrition Rate',
                color_continuous_scale=['#b1ffce', '#ac89ff', '#ff716c'],
                template='plotly_dark'
            )
            fig_sal.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                  coloraxis_showscale=False, showlegend=False,
                                  margin=dict(t=40,b=10,l=10,r=10))
            fig_sal.update_traces(marker_line_width=0)
            st.plotly_chart(fig_sal, use_container_width=True)

        with col_b:
            # Job Satisfaction vs Attrition
            js_attr = df.groupby('JobSatisfaction')['_left'].sum().reset_index()
            js_attr.columns = ['Job Satisfaction', 'Employees Left']
            fig_js = px.bar(
                js_attr, x='Job Satisfaction', y='Employees Left',
                title='Attrition Count by Job Satisfaction',
                color='Employees Left',
                color_continuous_scale=['#b1ffce', '#ac89ff', '#ff716c'],
                template='plotly_dark'
            )
            fig_js.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                 coloraxis_showscale=False,
                                 margin=dict(t=40,b=10,l=10,r=10))
            st.plotly_chart(fig_js, use_container_width=True)

        col_c, col_d = st.columns(2)

        with col_c:
            # Attrition Pie
            pie_data = df['Attrition'].value_counts().reset_index()
            pie_data.columns = ['Status', 'Count']
            fig_pie = px.pie(
                pie_data, names='Status', values='Count',
                title='Overall Attrition Split',
                color_discrete_map={'Yes': '#ff716c', 'No': '#b1ffce'},
                hole=0.55, template='plotly_dark'
            )
            fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                  margin=dict(t=40,b=10,l=10,r=10))
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_d:
            # Cluster Distribution
            if 'ClusterLabel' in df.columns:
                cl_data = df['ClusterLabel'].value_counts().reset_index()
                cl_data.columns = ['Segment', 'Count']
                fig_cl = px.bar(
                    cl_data, x='Count', y='Segment', orientation='h',
                    title='Employee Segmentation Distribution',
                    color='Segment',
                    color_discrete_sequence=['#ff716c','#ac89ff','#81ecff','#b1ffce'],
                    template='plotly_dark'
                )
                fig_cl.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                     showlegend=False, margin=dict(t=40,b=10,l=10,r=10))
                st.plotly_chart(fig_cl, use_container_width=True)
            else:
                st.info("Cluster labels not found in dataset. Re-run train_model.py.")

# ═══════════════════════════════════════════════════════════
# TAB 4 — PREDICTION HISTORY
# ═══════════════════════════════════════════════════════════
with tab_history:
    st.subheader("🕐 Prediction History")
    history_df = load_prediction_history()

    if history_df.empty:
        st.info("No predictions yet. Run an analysis in the **Predict & Explain** tab.")
    else:
        trend = get_risk_trend(history_df)
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Total Analyses",  len(history_df))
        h2.metric("High Risk",       int((history_df['risk_category'] == 'High Risk').sum()))
        h3.metric("Medium Risk",     int((history_df['risk_category'] == 'Medium Risk').sum()))
        h4.metric("Low Risk",        int((history_df['risk_category'] == 'Low Risk').sum()))
        h5.metric("Avg Risk Score",  round(history_df['risk_score'].mean(), 1))

        st.info(f"**Portfolio Trend:** {trend}")

        # Risk score trend chart
        if len(history_df) >= 3:
            trend_df = history_df.copy()
            trend_df.index = range(len(trend_df), 0, -1)
            trend_df = trend_df.reset_index().rename(columns={'index': 'Analysis #'})
            fig_trend = px.line(
                trend_df, x='Analysis #', y='risk_score',
                title='Risk Score Over Time (most recent on left)',
                markers=True, template='plotly_dark',
                color_discrete_sequence=['#81ecff']
            )
            fig_trend.add_hline(y=70, line_dash='dash', line_color='#ff716c',
                                annotation_text="High Risk Threshold")
            fig_trend.add_hline(y=40, line_dash='dash', line_color='#ac89ff',
                                annotation_text="Medium Risk Threshold")
            fig_trend.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                    margin=dict(t=40,b=10,l=10,r=10))
            st.plotly_chart(fig_trend, use_container_width=True)

        # Colour-coded dataframe
        def style_row(row):
            color_map = {'High Risk': '#ff716c22', 'Medium Risk': '#ac89ff22', 'Low Risk': '#b1ffce22'}
            bg = color_map.get(row['risk_category'], '')
            return [f'background-color: {bg}'] * len(row)

        display_cols = ['timestamp', 'Age', 'MonthlyIncome', 'JobSatisfaction',
                        'WorkLifeBalance', 'YearsAtCompany', 'risk_score',
                        'risk_category', 'prediction_label']
        st.dataframe(
            history_df[display_cols].style.apply(style_row, axis=1),
            use_container_width=True, hide_index=True
        )
