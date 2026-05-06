import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVR
from sklearn.metrics import mean_squared_error, r2_score
import os
import numpy as np

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────
MONTHLY_CSV = "monthly_orders_per_customer.csv"
MODEL_DIR   = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH    = os.path.join(MODEL_DIR, "order_predictor_svm.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "features.pkl")

FEATURES = [
    'orders_last_month',
    'orders_2m_ago',
    'orders_3m_ago',
    'rolling_mean_3m',
    'rolling_std_3m',
    'user_lifetime_avg',
    'months_active_so_far',
    'month_of_year',
    'lifetime_satisfaction_rate'
]

# ────────────────────────────────────────────────
# 1. Load data
# ────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(MONTHLY_CSV)
df['user_id'] = df['user_id'].astype(str).str.replace(r'\.0$', '', regex=True)
df['year_month'] = pd.to_datetime(df['year_month'] + '-01', errors='coerce')
df = df.dropna(subset=['year_month', 'order_count'])
df = df.sort_values(['user_id', 'year_month'])

print(f"Loaded {len(df)} rows ({df['user_id'].nunique()} unique users)")

# ────────────────────────────────────────────────
# 2. Feature engineering function
# ────────────────────────────────────────────────
def engineer_features(group):
    group = group.reset_index(drop=True)
    if len(group) < 2:
        return pd.DataFrame()

    group['next_month_orders'] = group['order_count'].shift(-1)

    group['orders_last_month'] = group['order_count'].shift(1)
    group['orders_2m_ago']     = group['order_count'].shift(2)
    group['orders_3m_ago']     = group['order_count'].shift(3)

    group['rolling_mean_3m'] = group['order_count'].shift(1).rolling(3, min_periods=1).mean()
    group['rolling_std_3m']  = group['order_count'].shift(1).rolling(3, min_periods=1).std()

    group['user_lifetime_avg'] = group['order_count'].shift(1).expanding(min_periods=1).mean()

    group['months_active_so_far'] = np.arange(1, len(group) + 1)

    group['month_of_year'] = group['year_month'].dt.month

    # Satisfaction rate
    if len(group) >= 3:
        recent_mean = group['order_count'].tail(3).mean()
        overall_mean = group['order_count'].mean()
        volatility = group['order_count'].std() / overall_mean if overall_mean > 0 else 0
        trend = recent_mean / overall_mean if overall_mean > 0 else 1.0
        sat = 80 + (trend - 1) * 30 - volatility * 80
        group['lifetime_satisfaction_rate'] = np.clip(sat, 35, 98)
    else:
        group['lifetime_satisfaction_rate'] = 72.0

    group = group.dropna(subset=['next_month_orders'])

    return group

# ────────────────────────────────────────────────
# 3. Apply feature engineering
# ────────────────────────────────────────────────
print("Creating supervised dataset...")
supervised = df.groupby('user_id', group_keys=False).apply(engineer_features).reset_index(drop=True)

# Remove rows with NaN in any feature used by the model
print(f"Before dropping NaNs: {len(supervised)} rows")
supervised = supervised.dropna(subset=FEATURES)
print(f"After dropping NaNs:  {len(supervised)} rows")

if len(supervised) < 5:
    print("WARNING: Very few training examples left. Model quality will be poor.")
    if len(supervised) == 0:
        raise ValueError("No usable rows after cleaning. Cannot train model.")

X = supervised[FEATURES]
y = supervised['next_month_orders']

# ────────────────────────────────────────────────
# 4. Train / test split & model
# ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training LinearSVR...")
model = LinearSVR(
    epsilon=0.5,
    C=5.0,
    loss='epsilon_insensitive',
    dual='auto',
    tol=1e-4,
    max_iter=20000
)

model.fit(X_train, y_train)

# ────────────────────────────────────────────────
# 5. Evaluate
# ────────────────────────────────────────────────
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nEvaluation:")
print(f"  MSE:          {mse:.4f}")
print(f"  R²:           {r2:.4f}")
print(f"  Mean target:  {y.mean():.2f}")
print(f"  Variance:     {y.var():.2f}")

# ────────────────────────────────────────────────
# 6. Save model
# ────────────────────────────────────────────────
joblib.dump(model, MODEL_PATH)
joblib.dump(FEATURES, FEATURES_PATH)

print(f"\nModel saved to:   {MODEL_PATH}")
print(f"Features saved to: {FEATURES_PATH}")
print("Done.")