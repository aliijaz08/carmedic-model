import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
import joblib

# ============================================================
# Step 1 - Load Dataset
# ============================================================
df = pd.read_csv('carmedic_FINAL.csv')
print(f"Dataset loaded: {df.shape[0]} rows")

# ============================================================
# Step 2 - Feature Engineering
#   car_age  : more meaningful than raw year
#   severity_ord : ordinal (Minor=1, Moderate=2, Severe=3)
#                  preserves natural order instead of arbitrary LabelEncoder numbers
# ============================================================
df['car_age']      = 2024 - df['year']
df['severity_ord'] = df['severity'].map({'Minor': 1, 'Moderate': 2, 'Severe': 3})

GLOBAL_MEAN = df['total_cost'].mean()

# ============================================================
# Step 3 - Target Encoding
#   Replaces LabelEncoder with the mean total_cost for each
#   category value. Much more informative for the model.
#   Cross-validation folds prevent data leakage during training.
# ============================================================
CAT_COLS = ['brand', 'model', 'fuel', 'problem_type']
kf = KFold(n_splits=5, shuffle=True, random_state=42)

for col in CAT_COLS:
    df[col + '_te'] = 0.0
    for tr_idx, val_idx in kf.split(df):
        fold_means = df.iloc[tr_idx].groupby(col)['total_cost'].mean()
        df.loc[df.index[val_idx], col + '_te'] = (
            df.iloc[val_idx][col].map(fold_means).fillna(GLOBAL_MEAN)
        )

print("Target encoding done (5-fold, no leakage)")

# Save full-dataset means for use at inference time
target_means = {col: df.groupby(col)['total_cost'].mean().to_dict() for col in CAT_COLS}

# ============================================================
# Step 4 - Prepare Features
# ============================================================
FEATURE_COLS = ['brand_te', 'model_te', 'car_age', 'fuel_te', 'problem_type_te', 'severity_ord']

X = df[FEATURE_COLS]
y = np.log(df['total_cost'])   # log transform reduces skew (2.0 -> 0.38)

print(f"Features: {FEATURE_COLS}")
print(f"Target  : log(total_cost)")

# ============================================================
# Step 5 - Split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain: {len(X_train)} rows   Test: {len(X_test)} rows")

# ============================================================
# Step 6 - Train
#   max_depth + min_samples_leaf constrain tree growth to
#   reduce overfitting on this small dataset (975 rows).
# ============================================================
print("\nTraining model...")
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("Training complete.")

# ============================================================
# Step 7 - Evaluate
# ============================================================
y_pred_test  = np.exp(model.predict(X_test))
y_pred_train = np.exp(model.predict(X_train))
y_true_test  = np.exp(y_test)
y_true_train = np.exp(y_train)

r2_test  = r2_score(y_true_test,  y_pred_test)
r2_train = r2_score(y_true_train, y_pred_train)
mae      = mean_absolute_error(y_true_test, y_pred_test)
mape     = mean_absolute_percentage_error(y_true_test, y_pred_test) * 100

print(f"\n=== MODEL PERFORMANCE ===")
print(f"R2  (test) : {r2_test:.3f}   ({r2_test*100:.1f}%)")
print(f"R2  (train): {r2_train:.3f}   (gap = {r2_train - r2_test:.3f})")
print(f"MAE        : {mae:,.0f} PKR  (avg prediction error)")
print(f"MAPE       : {mape:.1f}%  (avg % error per prediction)")

# ============================================================
# Step 8 - Save
# ============================================================
parts_ratio = float((df['parts_cost'] / df['total_cost']).mean())

joblib.dump(model,        'model.pkl')
joblib.dump(target_means, 'target_means.pkl')
joblib.dump(GLOBAL_MEAN,  'global_mean.pkl')
joblib.dump(parts_ratio,  'parts_ratio.pkl')

# valid_values drives the /options endpoint in the API
valid_values = {
    'brands':        sorted(df['brand'].unique().tolist()),
    'models':        sorted(df['model'].unique().tolist()),
    'fuels':         sorted(df['fuel'].unique().tolist()),
    'problem_types': sorted(df['problem_type'].unique().tolist()),
    'severities':    ['Minor', 'Moderate', 'Severe'],
}
joblib.dump(valid_values, 'valid_values.pkl')

print("\nSaved: model.pkl, target_means.pkl, global_mean.pkl, parts_ratio.pkl, valid_values.pkl")
