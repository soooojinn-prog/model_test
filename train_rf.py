import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 데이터 로드
df = pd.read_csv("data.csv")

features = ["temperature", "is_weekend", "promotion", "competitors_price", "ad_spend", "store_traffic"]
X = df[features]
y = df["sales"]

# Train/Test 분리 (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 모델 학습
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 예측
y_pred = model.predict(X_test)

# 평가 지표
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print("=" * 40)
print("        Random Forest 평가 결과")
print("=" * 40)
print(f"  MAE  : {mae:>15,.0f} 원")
print(f"  RMSE : {rmse:>15,.0f} 원")
print(f"  MAPE : {mape:>14.2f} %")
print(f"  R²   : {r2:>14.4f}")
print("=" * 40)

# Cross-validation R²
cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print(f"\n  5-Fold CV R² : {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

# Feature Importance
print("\n  Feature Importance")
print("-" * 40)
importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
for feat, imp in importances.items():
    bar = "#" * int(imp * 40)
    print(f"  {feat:<20} {imp:.4f}  {bar}")

# 예측 vs 실제 샘플
print("\n  예측 vs 실제 (테스트 샘플 5개)")
print("-" * 40)
result = pd.DataFrame({"실제": y_test.values, "예측": y_pred.astype(int)})
result["오차율(%)"] = ((result["예측"] - result["실제"]) / result["실제"] * 100).round(2)
print(result.head().to_string(index=False))
