# Train.py — FINAL WORKING CODE (copy-paste everything)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import matplotlib.pyplot as plt

# CORRECT PATH — use forward slash or raw string
df = pd.read_csv(r"C:\Users\hp\Desktop\AI\Medical_Cost_Prediction\Medical_cost_prediction.csv")   
# OR use this if CSV is in same folder:
# df = pd.read_csv("Medical_cost_prediction.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Encode categorical columns
le = LabelEncoder()
df['sex_encoded'] = le.fit_transform(df['sex'])
df['smoker_encoded'] = le.fit_transform(df['smoker'])
df['region_encoded'] = le.fit_transform(df['region'])

# Features and log-transform target
X = df[['age', 'sex_encoded', 'bmi', 'children', 'smoker_encoded', 'region_encoded']]
y = np.log1p(df['charges'])

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train XGBoost
model = xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05,
                         subsample=0.9, colsample_bytree=0.8, random_state=42)
model.fit(X_train_scaled, y_train)

# Predict & reverse log
pred_test = np.expm1(model.predict(X_test_scaled))
actual_test = np.expm1(y_test)

# Results
mae = mean_absolute_error(actual_test, pred_test)
rmse = np.sqrt(mean_squared_error(actual_test, pred_test))
r2 = r2_score(actual_test, pred_test)

print(f"\nTEST RESULTS:")
print(f"   MAE  : ${mae:,.0f}")
print(f"   RMSE : ${rmse:,.0f}")
print(f"   R²   : {r2:.4f}")

# Plot
plt.figure(figsize=(10, 7))
plt.scatter(actual_test, pred_test, alpha=0.7, color='purple')
plt.plot([actual_test.min(), actual_test.max()], [actual_test.min(), actual_test.max()], 'r--', lw=2)
plt.xlabel("Actual Charges ($)")
plt.ylabel("Predicted Charges ($)")
plt.title("Medical Cost Prediction - XGBoost (R² = {:.3f})".format(r2))
plt.tight_layout()
plt.savefig("Medical_Cost_Prediction_Result.png", dpi=300)
plt.show()

print("\nSUCCESS! Check the beautiful plot → push to GitHub now!")