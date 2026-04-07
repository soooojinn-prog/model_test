import pandas as pd
import numpy as np

np.random.seed(42)
n = 100

dates = pd.date_range(start="2024-01-01", periods=n, freq="D")

# Features
temperature = np.random.uniform(5, 35, n)          # 기온 (°C)
is_weekend = (dates.dayofweek >= 5).astype(int)     # 주말 여부
promotion = np.random.binomial(1, 0.3, n)           # 프로모션 여부
competitors_price = np.random.uniform(8000, 15000, n)  # 경쟁사 가격
ad_spend = np.random.uniform(100000, 500000, n)     # 광고비 (원)
store_traffic = np.random.randint(200, 1000, n)     # 방문객 수

# 매출 = 기본값 + 각 feature 영향 + 노이즈
sales = (
    5000000
    + temperature * 50000
    + is_weekend * 800000
    + promotion * 1200000
    - competitors_price * 100
    + ad_spend * 2
    + store_traffic * 3000
    + np.random.normal(0, 300000, n)
).astype(int)

df = pd.DataFrame({
    "date": dates.strftime("%Y-%m-%d"),
    "temperature": temperature.round(1),
    "is_weekend": is_weekend,
    "promotion": promotion,
    "competitors_price": competitors_price.round(0).astype(int),
    "ad_spend": ad_spend.round(0).astype(int),
    "store_traffic": store_traffic,
    "sales": sales,
})

df.to_csv("data.csv", index=False, encoding="utf-8-sig")
print(df.head())
print(f"\n총 {len(df)}개 행 생성 완료")
print(df.describe())
