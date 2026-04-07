import pandas as pd
import numpy as np

np.random.seed(42)

districts = [
    '망원1동', '망원2동', '합정동', '서교동', '동교동', '성산1동',
    '성산2동', '상암동', '대흥동', '용강동', '도화동', '마포동',
    '공덕동', '아현동', '염리동', '노고산동'
]

n = len(districts)

floating_weekday = np.random.randint(5000, 20001, n)
floating_weekend = np.random.randint(8000, 30001, n)
competition_count = np.random.randint(1, 21, n)
rent_monthly = np.random.randint(150, 501, n) * 10000
closure_rate = np.round(np.random.uniform(0.01, 0.08, n), 4)
age_20_39_ratio = np.round(np.random.uniform(0.25, 0.55, n), 4)

# 각 피처를 0~1 정규화 후 가중 합산 → 1000만~4000만 범위로 스케일링
def norm(arr, lo, hi):
    return (arr - lo) / (hi - lo)

score = (
    + 0.30 * norm(floating_weekday,   5000,   20000)   # 양(+)
    + 0.20 * norm(floating_weekend,   8000,   30000)   # 양(+)
    - 0.15 * norm(competition_count,  1,      20)      # 음(-)
    - 0.15 * norm(rent_monthly,       1500000, 5000000) # 음(-)
    - 0.10 * norm(closure_rate,       0.01,   0.08)    # 음(-)
    + 0.10 * norm(age_20_39_ratio,    0.25,   0.55)    # 양(+)
)
# score 범위: 이론상 -0.4 ~ 0.6 → 노이즈 포함 후 0~1로 재정규화
noise = np.random.normal(0, 0.05, n)
score = np.clip(score + noise, 0, 1)

# 1000만 ~ 4000만 선형 매핑, 만원 단위 반올림
monthly_revenue = (10000000 + score * 30000000).astype(int)
monthly_revenue = (monthly_revenue // 10000) * 10000

df = pd.DataFrame({
    'district': districts,
    'floating_population_weekday': floating_weekday,
    'floating_population_weekend': floating_weekend,
    'competition_count': competition_count,
    'rent_monthly': rent_monthly,
    'closure_rate': closure_rate,
    'age_20_39_ratio': age_20_39_ratio,
    'monthly_revenue': monthly_revenue,
})

print(df.to_string(index=False))
print(f"\n[통계 요약]")
print(df.describe())

csv_path = 'mapo_commercial_data.csv'
df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\nCSV 저장 완료: {csv_path}")
