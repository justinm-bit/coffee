import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
import os
from datetime import datetime

# ────────────────────────────────────────────────
# 1. Load monthly data (your existing file)
# ────────────────────────────────────────────────
MONTHLY_CSV = "monthly_orders_per_customer.csv"  # ← change path if needed

df_monthly = pd.read_csv(MONTHLY_CSV)

# Clean & prepare (same as in your Flask app)
df_monthly['user_id'] = df_monthly['user_id'].astype(str).str.replace(r'\.0$', '', regex=True)
df_monthly['year_month'] = pd.to_datetime(df_monthly['year_month'] + '-01', errors='coerce')
df_monthly = df_monthly.dropna(subset=['year_month'])
df_monthly = df_monthly.sort_values(['user_id', 'year_month'])

# ────────────────────────────────────────────────
# 2. Create supervised dataset: predict next month's orders
# ────────────────────────────────────────────────
def create_features(group):
    group = group.reset_index(drop=True)
    if len(group) < 2:
        return pd.DataFrame()  # skip users with < 2 months

    # Shift to get next month's target
    group['next_month_orders'] = group['order_count'].shift(-1)

    # Lags
    group['orders_last_month']  = group['order_count'].shift(1)
    group['orders_2m_ago']      = group['order_count'].shift(2)
    group['orders_3m_ago']      = group['order_count'].shift(3)

    # Rolling 3-month (using previous windows — avoid data leak)
    group['rolling_mean_3m'] = group['order_count'].shift(1).rolling(3, min_periods=1).mean()
    group['rolling_std_3m']  = group['order_count'].shift(1).rolling(3, min_periods=1).std().fillna(0)

    # Lifetime avg up to previous month
    group['user_lifetime_avg'] = group['order_count'].shift(1).expanding().mean().fillna(0)

    # Months active so far (before current row)
    group['months_active_so_far'] = range(1, len(group) + 1)

    # Current month as seasonal feature (1–12)
    group['month_of_year'] = group['year_month'].dt.month

    # Drop rows where we don't have target (last month per user)
    group = group.dropna(subset=['next_month_orders'])

    return group

# Apply per user
supervised = df_monthly.groupby('user_id').apply(create_features, include_groups=False).reset_index(drop=True)

# Final feature list — must match exactly what Flask uses
FEATURES = [
    'orders_last_month',
    'orders_2m_ago',
    'orders_3m_ago',
    'rolling_mean_3m',
    'rolling_std_3m',
    'user_lifetime_avg',
    'months_active_so_far',
    'month_of_year'
]

X = supervised[FEATURES]
y = supervised['next_month_orders']

print(f"Prepared supervised dataset: {len(X):,} rows")

# ────────────────────────────────────────────────
# 3. Scale (mandatory for SVR)
# ────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ────────────────────────────────────────────────
# 4. Train / test split
#   → Better: time-based or last-month-per-user, but simple split for now
# ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ────────────────────────────────────────────────
# 5. SVR model
# ────────────────────────────────────────────────
model = SVR(
    kernel='rbf',      # usually best; try 'linear' if you want faster / simpler
    C=5.0,             # start moderate — tune later (1–100 range common)
    epsilon=0.5,       # tolerance — larger = smoother, less overfitting to noise
    gamma='scale',
    max_iter=10000     # prevent very long training
)

print("Training SVR...")
model.fit(X_train, y_train)

# ────────────────────────────────────────────────
# 6. Evaluate
# ────────────────────────────────────────────────
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print(f"MSE : {mse:.4f}")
print(f"R²  : {r2:.4f}")
print(f"Mean target: {y.mean():.2f} → baseline MSE would be around {y.var():.2f}")

# ────────────────────────────────────────────────
# 7. Save everything
# ────────────────────────────────────────────────
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model,   os.path.join(MODEL_DIR, "order_predictor_svr.pkl"))
joblib.dump(scaler,  os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(FEATURES, os.path.join(MODEL_DIR, "features.pkl"))

print("SVR model, scaler, and features saved successfully.")