from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
from datetime import datetime
import numpy as np

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "order_predictor_svm.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "features.pkl")
MONTHLY_CSV = os.path.join(BASE_DIR, "monthly_orders_per_customer.csv")

model = None
FEATURES = None
monthly_df = None

def load_resources():
    global model, FEATURES, monthly_df
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            print("SVM model loaded")
        if os.path.exists(FEATURES_PATH):
            FEATURES = joblib.load(FEATURES_PATH)
            print(f"Features: {FEATURES}")
        if os.path.exists(MONTHLY_CSV):
            df = pd.read_csv(MONTHLY_CSV)
            df['user_id'] = df['user_id'].astype(str).str.replace(r'\.0$', '', regex=True)
            df['year_month'] = pd.to_datetime(df['year_month'] + '-01', errors='coerce')
            df = df.dropna(subset=['year_month'])
            df = df.sort_values(['user_id', 'year_month'])
            monthly_df = df
            print(f"Monthly data: {len(df)} rows")
    except Exception as e:
        print(f"Load error: {e}")

load_resources()

@app.route("/", methods=["GET", "POST"])
def index():
    context = {
        "prediction": None,
        "user_id": "",
        "recent_history": [],
        "recent_stats": {},
        "error": None,
        "model_ready": model is not None and FEATURES is not None,
        "form_data": {},
    }

    if request.method == "POST":
        user_id = request.form.get("user_id", "").strip()
        context["user_id"] = user_id

        orders_last = orders_2ago = orders_3ago = 0.0
        rolling_mean = rolling_std = lifetime_avg = 0.0
        months_active = 1
        current_month = datetime.now().month
        satisfaction_rate = 72.0

        if user_id and monthly_df is not None:
            user_data = monthly_df[monthly_df["user_id"] == user_id].copy()
            if not user_data.empty:
                user_data = user_data.sort_values("year_month", ascending=False)
                recent = user_data.head(12)

                context["recent_history"] = [
                    {"month": r["year_month"].strftime("%Y-%m"), "orders": int(r["order_count"])}
                    for _, r in recent.iterrows()
                ]

                context["recent_stats"] = {
                    "total_orders_shown": int(recent["order_count"].sum()),
                    "avg_recent": round(recent["order_count"].mean(), 2) if not recent.empty else 0,
                    "max_recent": int(recent["order_count"].max()) if not recent.empty else 0,
                    "months_shown": len(recent),
                }

                if len(user_data) >= 1: orders_last = float(user_data.iloc[0]["order_count"])
                if len(user_data) >= 2: orders_2ago = float(user_data.iloc[1]["order_count"])
                if len(user_data) >= 3: orders_3ago = float(user_data.iloc[2]["order_count"])

                last3 = user_data.head(3)["order_count"]
                rolling_mean = round(last3.mean(), 2) if not last3.empty else 0
                rolling_std  = round(last3.std(),  2) if len(last3) > 1 else 0

                lifetime_avg = round(user_data["order_count"].mean(), 2) if not user_data.empty else 0
                months_active = len(user_data)

                if len(user_data) >= 3:
                    recent_mean = user_data.head(3)["order_count"].mean()
                    overall_mean = user_data["order_count"].mean()
                    volatility = user_data["order_count"].std() / overall_mean if overall_mean > 0 else 0
                    trend = recent_mean / overall_mean if overall_mean > 0 else 1.0
                    satisfaction_rate = 80 + (trend - 1) * 30 - volatility * 80
                    satisfaction_rate = max(35, min(98, satisfaction_rate))

                context["recent_stats"]["satisfaction_rate"] = round(satisfaction_rate, 1)

        # Form overrides
        try:
            orders_last   = float(request.form.get("orders_last_month", orders_last))
            orders_2ago   = float(request.form.get("orders_2m_ago", orders_2ago))
            orders_3ago   = float(request.form.get("orders_3m_ago", orders_3ago))
            rolling_mean  = float(request.form.get("rolling_mean_3m", rolling_mean))
            rolling_std   = float(request.form.get("rolling_std_3m", rolling_std))
            lifetime_avg  = float(request.form.get("user_lifetime_avg", lifetime_avg))
            months_active = int(float(request.form.get("months_active_so_far", months_active)))
            current_month = int(float(request.form.get("month_of_year", current_month)))
            satisfaction_rate = float(request.form.get("lifetime_satisfaction_rate", satisfaction_rate))
        except ValueError:
            context["error"] = "Some inputs were invalid — using auto-filled values"

        context["form_data"] = {
            "orders_last_month": orders_last,
            "orders_2m_ago": orders_2ago,
            "orders_3m_ago": orders_3ago,
            "rolling_mean_3m": rolling_mean,
            "rolling_std_3m": rolling_std,
            "user_lifetime_avg": lifetime_avg,
            "months_active_so_far": months_active,
            "month_of_year": current_month,
            "lifetime_satisfaction_rate": round(satisfaction_rate, 1),
        }

        if context["model_ready"]:
            try:
                row = [
                    orders_last, orders_2ago, orders_3ago,
                    rolling_mean, rolling_std, lifetime_avg,
                    months_active, current_month, satisfaction_rate
                ]
                X = pd.DataFrame([row], columns=FEATURES)
                pred = model.predict(X)[0]
                context["prediction"] = max(0, round(float(pred), 2))
            except Exception as e:
                context["error"] = f"Prediction failed: {str(e)}"
        else:
            context["error"] = "Model not loaded — check model files"

    return render_template("index.html", **context)


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5005)