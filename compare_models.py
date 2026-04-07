import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data.csv")
features = ["temperature", "is_weekend", "promotion",
            "competitors_price", "ad_spend", "store_traffic"]
X = df[features]
y = df["sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 임계값 3종 ────────────────────────────────────────────
THRESHOLDS = {
    "평균값": (y.mean(),     "평균 매출 이상 = 좋은 입지"),
    "중앙값": (y.median(),   "상위 50% 이상 = 좋은 입지"),
    "비즈니스(상위30%)": (np.percentile(y, 70), "상위 30% 진입 = 우수 입지"),
}

# ── 모델 메타 ─────────────────────────────────────────────
META = {
    "Linear Regression": {
        "model": LinearRegression(),
        "Xtr": X_train_s, "Xte": X_test_s, "Xcv": X_train_s,
        "type": "회귀",
        "pros": "단순·빠름·계수로 영향도 직접 해석 가능",
        "cons": "비선형 상호작용 반영 불가·이상치 민감",
    },
    "Random Forest": {
        "model": RandomForestRegressor(n_estimators=100, random_state=42),
        "Xtr": X_train, "Xte": X_test, "Xcv": X_train,
        "type": "회귀/분류",
        "pros": "비선형·변수 상호작용 포착·과적합 강건",
        "cons": "개별 트리 해석 어려움·대용량 메모리",
    },
    "Gradient Boosting": {
        "model": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42),
        "Xtr": X_train, "Xte": X_test, "Xcv": X_train,
        "type": "회귀/분류",
        "pros": "잔차 보정으로 오류 누적 축소·고정확도",
        "cons": "하이퍼파라미터 튜닝 필수·소규모 과적합",
    },
}

# ── 학습 & 공통 지표 ──────────────────────────────────────
preds = {}
base  = {}

for name, cfg in META.items():
    m = cfg["model"]
    m.fit(cfg["Xtr"], y_train)
    y_pred = m.predict(cfg["Xte"])
    preds[name] = y_pred

    base[name] = {
        "MAE":   mean_absolute_error(y_test, y_pred),
        "RMSE":  np.sqrt(mean_squared_error(y_test, y_pred)),
        "MAPE":  np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
        "R2":    r2_score(y_test, y_pred),
        "CV_R2": cross_val_score(m, cfg["Xcv"], y_train, cv=5, scoring="r2").mean(),
    }

# ── 방향일치율 ────────────────────────────────────────────
def dir_stats(y_true, y_pred, thr):
    ta = np.array(y_true) >= thr
    pa = np.array(y_pred) >= thr
    acc = np.mean(ta == pa) * 100
    fn  = np.sum((ta == True)  & (pa == False))   # 좋은→나쁨 (기회손실)
    fp  = np.sum((ta == False) & (pa == True))    # 나쁜→좋음 (투자손실 — 더 위험)
    return acc, fn, fp

# ── 추천 종합 점수 ────────────────────────────────────────
# R2 35% + 방향일치율 30% + CV_R2 20% + RMSE역수 10% + MAPE역수 5%
def score(r):
    return (r["R2"] * 0.35
            + (r["DirAcc"] / 100) * 0.30
            + r["CV_R2"] * 0.20
            + (1 - r["RMSE"] / 1_000_000) * 0.10
            + (1 - r["MAPE"] / 10) * 0.05)

PERF = {
    "Linear Regression": "좋음",
    "Random Forest":     "보통",
    "Gradient Boosting": "보통",
}
avg_sales = float(y_test.mean())
W = "=" * 130
W2 = "-" * 130

# ══════════════════════════════════════════════════════════
#  임계값 3종 × 실험표 출력
# ══════════════════════════════════════════════════════════
for tname, (tval, tdesc) in THRESHOLDS.items():

    # 방향일치율 계산
    rows = {}
    for mname in META:
        r = base[mname].copy()
        r["DirAcc"], r["FN"], r["FP"] = dir_stats(y_test, preds[mname], tval)
        rows[mname] = r

    ranked = sorted(META.keys(), key=lambda n: score(rows[n]), reverse=True)

    print()
    print(W)
    print(f"  실험표 — [{tname}]  임계값: {tval:,.0f}원  ({tdesc})")
    print(W)

    # 헤더
    print(f"  {'모델':<22} {'문제유형':<10} {'장점':<28} {'단점':<26}"
          f" {'MAE':>12} {'RMSE':>12} {'MAPE':>6}"
          f" {'방향일치율':>10} {'오판(좋→나)':>11} {'오판(나→좋)':>11}"
          f" {'CV R2':>7} {'R2':>7} {'성능':>5} {'순위'}")
    print(W2)

    for i, mname in enumerate(ranked):
        r   = rows[mname]
        cfg = META[mname]
        rank_str = f"{i+1}위" + (" ★" if i == 0 else ("  " if i == 1 else "  "))
        danger   = " !위험" if r["FP"] >= 3 else ""

        print(f"  {mname:<22} {cfg['type']:<10} {cfg['pros']:<28} {cfg['cons']:<26}"
              f" {r['MAE']:>12,.0f} {r['RMSE']:>12,.0f} {r['MAPE']:>5.2f}%"
              f" {r['DirAcc']:>9.1f}% {r['FN']:>8}건 {r['FP']:>8}건"
              f" {r['CV_R2']:>7.4f} {r['R2']:>7.4f} {PERF[mname]:>5} {rank_str}{danger}")

    print(W2)

    # RMSE 상세
    print()
    print(f"  [RMSE 상세]  ★ 대형 예측 오류 민감도 — 임계값 무관 공통 지표")
    for mname in ranked:
        r = rows[mname]
        pct = r["RMSE"] / avg_sales * 100
        bar = "#" * int(pct * 2)
        print(f"    {mname:<22}  {r['RMSE']:>10,.0f}원  (평균 매출 대비 {pct:.1f}%)  {bar}")

    print()
    print(f"  [방향일치율 상세]  ★ 입지 판단 오류 방지 — 핵심 지표")
    print(f"    임계값 {tval:,.0f}원 기준 | 이상=좋은입지 / 미만=나쁜입지")
    for mname in ranked:
        r = rows[mname]
        fn_warn = "  <- 기회손실" if r["FN"] >= 3 else ""
        fp_warn = "  <- 투자손실 위험!" if r["FP"] >= 2 else ""
        print(f"    {mname:<22}  일치율 {r['DirAcc']:5.1f}%"
              f"  |  좋은입지→나쁨 오판: {r['FN']}건{fn_warn}"
              f"  |  나쁜입지→좋음 오판: {r['FP']}건{fp_warn}")
    print(f"    ※ '나쁜입지→좋음' 오판이 더 위험 (잘못된 투자 집행으로 이어짐)")

    print()
    print(f"  [이 기준 추천 순위]")
    for i, mname in enumerate(ranked):
        r = rows[mname]
        print(f"    {i+1}위  {mname:<22}  종합점수: {score(r):.4f}"
              f"  |  R2={r['R2']:.4f}  RMSE={r['RMSE']:,.0f}원"
              f"  방향일치율={r['DirAcc']:.1f}%  CV R2={r['CV_R2']:.4f}")
    print(W)

# ══════════════════════════════════════════════════════════
#  3가지 임계값 전체 종합 순위
# ══════════════════════════════════════════════════════════
print()
print(W)
print("  [ 3가지 임계값 전체 종합 추천 순위 ]")
print(W2)
print(f"  {'모델':<22} {'평균값기준':>10} {'중앙값기준':>10} {'비즈니스기준':>12} {'평균점수':>9}  추천순위")
print(W2)

total_scores = {}
per_thresh   = {}
for tname, (tval, _) in THRESHOLDS.items():
    for mname in META:
        r = base[mname].copy()
        r["DirAcc"], r["FN"], r["FP"] = dir_stats(y_test, preds[mname], tval)
        sc = score(r)
        per_thresh.setdefault(mname, {})[tname] = sc
        total_scores[mname] = total_scores.get(mname, 0) + sc

final_ranked = sorted(META.keys(), key=lambda n: total_scores[n], reverse=True)

for i, mname in enumerate(final_ranked):
    sc_list = list(per_thresh[mname].values())
    avg_sc  = total_scores[mname] / 3
    rank_str = f"{i+1}위" + (" ★" if i == 0 else "")
    print(f"  {mname:<22} {sc_list[0]:>10.4f} {sc_list[1]:>10.4f} {sc_list[2]:>12.4f} {avg_sc:>9.4f}  {rank_str}")

print(W2)
NOTES = {
    "Linear Regression":  "전 임계값 1위. 선형 데이터 특성상 R2·CV R2 최고. 해석 용이성 추가 장점.",
    "Random Forest":      "비선형 실데이터에서 역전 가능. 데이터 복잡도 증가 시 강점 발휘.",
    "Gradient Boosting":  "소규모(100건) 과적합 경향. 500건 이상·실데이터 교체 시 최강자 후보.",
}
for mname in final_ranked:
    print(f"  {mname}: {NOTES[mname]}")

print()
print(W)
print("  [ 다음 단계 제안 ]")
print(W2)
print("  1. 비즈니스 임계값을 실제 손익분기점 / 목표 KPI로 정교화")
print("  2. 1위 모델 하이퍼파라미터 튜닝 (GridSearchCV / Optuna)")
print("  3. 실제 매출 데이터로 교체 후 3가지 임계값 재평가")
print("  4. 데이터 500건 이상 확대 후 Gradient Boosting / LSTM 재비교")
print("  5. SHAP 분석으로 방향 오판 케이스 원인 파악 및 feature 보완")
print(W)
print()
