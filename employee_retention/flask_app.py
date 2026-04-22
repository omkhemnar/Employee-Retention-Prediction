from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import os
from utils import (
    calculate_risk_score, get_risk_category, get_risk_color,
    generate_recommendations, get_top_contributing_factors, factor_direction_label,
    save_prediction_to_history, load_prediction_history, get_risk_trend,
    generate_analytics_insights, what_if_predict
)

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────

def load_models():
    try:
        with open('model.pkl',  'rb') as f: model_data = pickle.load(f)
        with open('scaler.pkl', 'rb') as f: scaler     = pickle.load(f)
        with open('kmeans.pkl', 'rb') as f: kmeans     = pickle.load(f)
        # pipeline is optional (created after upgrade)
        pipeline = None
        if os.path.exists('pipeline.pkl'):
            with open('pipeline.pkl', 'rb') as f: pipeline = pickle.load(f)
        return model_data, scaler, kmeans, pipeline
    except Exception as e:
        print(f"[load_models error] {e}")
        return None, None, None, None


CLUSTER_LABELS = {
    0: "Stable Veterans",
    1: "High-Flight-Risk",
    2: "New Hires",
    3: "Overworked Performers",
}

FEATURE_NAMES = [
    'Age', 'MonthlyIncome', 'JobSatisfaction', 'WorkLifeBalance',
    'YearsAtCompany', 'YearsSinceLastPromotion', 'PerformanceRating', 'WorkHoursPerDay'
]


# ─────────────────────────────────────────────────────────────
# HELPER — build result_data dict from a prediction
# ─────────────────────────────────────────────────────────────

def _build_result(model, scaler, kmeans, pipeline, feature_names, input_data):
    input_df     = pd.DataFrame([input_data], columns=feature_names)
    input_scaled = scaler.transform(input_df)
    scaled_df    = pd.DataFrame(input_scaled, columns=feature_names)

    prediction   = model.predict(scaled_df)[0]
    prob         = model.predict_proba(scaled_df)[0]
    leave_prob   = float(prob[1])
    risk_score   = calculate_risk_score(leave_prob)
    risk_cat     = get_risk_category(risk_score)
    risk_color   = get_risk_color(risk_cat)

    cluster      = int(kmeans.predict(input_scaled)[0])
    segment      = CLUSTER_LABELS.get(cluster, f"Segment {cluster}")

    if prediction == 1:
        status       = "High Risk – Likely to Leave"
        status_class = "risk-high"
    else:
        status       = "Low Risk – Likely to Stay"
        status_class = "risk-low"

    top_factors_raw = get_top_contributing_factors(model, scaled_df)
    top_factors = [
        {
            'name':      f,
            'value':     input_data[f],
            'impact':    round(imp, 4),
            'direction': factor_direction_label(imp),
        }
        for f, imp, _ in top_factors_raw
    ]

    recs = generate_recommendations(input_data)

    return {
        'status':        status,
        'status_class':  status_class,
        'risk_score':    risk_score,
        'risk_category': risk_cat,
        'risk_color':    risk_color,
        'leave_prob':    round(leave_prob * 100, 1),
        'segment':       segment,
        'factors':       top_factors,
        'recommendations': recs,
        'is_high_risk':  risk_score > 70,
    }


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def home():
    model_data, _, _, _ = load_models()
    if not model_data:
        return "⚠️ Models not found. Please run <code>python train_model.py</code> first.", 503
    history_df = load_prediction_history()
    trend      = get_risk_trend(history_df)
    recent     = history_df.head(5).to_dict('records') if not history_df.empty else []
    return render_template("index.html",
                           data={}, result=None,
                           trend=trend, recent=recent)


@app.route("/predict", methods=["POST"])
def predict():
    model_data, scaler, kmeans, pipeline = load_models()
    if not model_data:
        return render_template("index.html", data={}, result=None,
                               error="Models not found. Run train_model.py first.",
                               trend="", recent=[])

    model         = model_data['model']
    feature_names = model_data['feature_names']

    try:
        input_data = {
            'Age':                     int(request.form['Age']),
            'MonthlyIncome':           float(request.form['MonthlyIncome']),
            'JobSatisfaction':         int(request.form['JobSatisfaction']),
            'WorkLifeBalance':         int(request.form['WorkLifeBalance']),
            'YearsAtCompany':          int(request.form['YearsAtCompany']),
            'YearsSinceLastPromotion': int(request.form['YearsSinceLastPromotion']),
            'PerformanceRating':       int(request.form['PerformanceRating']),
            'WorkHoursPerDay':         float(request.form['WorkHoursPerDay']),
        }

        result_data = _build_result(model, scaler, kmeans, pipeline,
                                    feature_names, input_data)

        # Save to history
        save_prediction_to_history(input_data, result_data)

        history_df = load_prediction_history()
        trend      = get_risk_trend(history_df)
        recent     = history_df.head(5).to_dict('records')

        return render_template("index.html",
                               data=input_data, result=result_data,
                               trend=trend, recent=recent)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template("index.html", data={}, result=None,
                               error=str(e), trend="", recent=[])


@app.route("/analytics")
def analytics():
    eda_path = "eda_dataset.csv"
    if not os.path.exists(eda_path):
        return render_template("analytics.html", charts_data=None,
                               insights=["EDA dataset not found. Run train_model.py first."])

    df       = pd.read_csv(eda_path)
    insights = generate_analytics_insights(df)

    # ── Chart data serialisation ───────────────────────────────
    # Attrition by Salary bracket
    df['SalaryBracket'] = pd.cut(
        df['MonthlyIncome'],
        bins=[0, 3000, 6000, 10000, 25000],
        labels=['<$3K', '$3K-6K', '$6K-10K', '>$10K']
    )
    salary_attr = df.groupby('SalaryBracket', observed=True).apply(
        lambda g: (g['Attrition'].str.lower() == 'yes').mean() * 100
    ).round(1)

    # Job Satisfaction vs Attrition count
    job_sat = df.groupby('JobSatisfaction').apply(
        lambda g: (g['Attrition'].str.lower() == 'yes').sum()
    )

    # Overall attrition pie
    total     = len(df)
    left      = (df['Attrition'].str.lower() == 'yes').sum()
    stayed    = total - left

    # Cluster distribution
    cluster_dist = {}
    if 'ClusterLabel' in df.columns:
        cluster_dist = df['ClusterLabel'].value_counts().to_dict()

    charts_data = {
        'salary_labels':    [str(x) for x in salary_attr.index.tolist()],
        'salary_rates':     salary_attr.tolist(),
        'jobsat_labels':    [str(x) for x in job_sat.index.tolist()],
        'jobsat_counts':    job_sat.tolist(),
        'pie_labels':       ['Left', 'Stayed'],
        'pie_values':       [int(left), int(stayed)],
        'cluster_labels':   list(cluster_dist.keys()),
        'cluster_counts':   list(cluster_dist.values()),
        'total_employees':  total,
        'attrition_rate':   round(left / total * 100, 1),
    }

    return render_template("analytics.html",
                           charts_data=charts_data, insights=insights)


@app.route("/history")
def history():
    history_df = load_prediction_history()
    trend      = get_risk_trend(history_df)
    records    = history_df.to_dict('records') if not history_df.empty else []

    # Compute simple stats
    stats = {}
    if not history_df.empty:
        stats = {
            'total':    len(history_df),
            'high':     (history_df['risk_category'] == 'High Risk').sum(),
            'medium':   (history_df['risk_category'] == 'Medium Risk').sum(),
            'low':      (history_df['risk_category'] == 'Low Risk').sum(),
            'avg_risk': round(history_df['risk_score'].mean(), 1),
        }
    return render_template("history.html",
                           records=records, trend=trend, stats=stats)


@app.route("/whatif", methods=["POST"])
def whatif():
    """JSON API: accepts original + modified inputs, returns risk delta."""
    model_data, scaler, kmeans, pipeline = load_models()
    if not model_data or not pipeline:
        return jsonify({"error": "pipeline.pkl not found. Re-run train_model.py."}), 503

    try:
        body     = request.get_json(force=True)
        original = body.get("original", {})
        modified = body.get("modified", {})

        # Cast to correct types
        def _cast(d):
            return {
                'Age':                     int(d.get('Age', 30)),
                'MonthlyIncome':           float(d.get('MonthlyIncome', 5000)),
                'JobSatisfaction':         int(d.get('JobSatisfaction', 3)),
                'WorkLifeBalance':         int(d.get('WorkLifeBalance', 3)),
                'YearsAtCompany':          int(d.get('YearsAtCompany', 5)),
                'YearsSinceLastPromotion': int(d.get('YearsSinceLastPromotion', 1)),
                'PerformanceRating':       int(d.get('PerformanceRating', 3)),
                'WorkHoursPerDay':         float(d.get('WorkHoursPerDay', 8)),
            }

        result = what_if_predict(
            _cast(original), _cast(modified),
            pipeline, FEATURE_NAMES
        )
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
