"""
predict_revenue() 함수 뼈대
- 모델: LightGBM (lgb_v2.pkl)
- 입력: district_data (dict)
- 출력 1: estimated_monthly_revenue (월매출 추정값, int)
- 출력 2: bep_months (BEP 월수, int)
- 출력 3: monthly_projection (12개월 흐름, list of dict)
- 출력 4: location_score (상권 입지 점수, int)
- 출력 5: survival_probability_12m (생존확률, float)
- 출력 6: shap_explanation (SHAP 피처 기여도 상위 5개, list of dict)
"""

import pickle
import pandas as pd
import shap
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# ── 경로 설정 ────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent / "lgb_v2.pkl"             # 모델 파일 경로
DATA_PATH  = Path(__file__).parent.parent / "data" / "processed" / "model_v2_ready.csv"

# ── 피처 순서 고정 (학습 시와 동일한 컬럼 순서 유지) ────
FEATURE_COLS = [
    "STDR_YYQU_CD",          # 기준 년분기 코드 (YYYYQ)
    "TRDAR_SE_CD_NM",        # 상권 구분명 (골목상권 / 발달상권 / 전통시장)
    "TRDAR_CD_NM",           # 상권명
    "SVC_INDUTY_CD_NM",      # 업종명
    "dong_name",             # 행정동명
    "TOT_FLPOP_CO",          # 총 유동인구 수
    "store_count",           # 점포 수
    "open_count",            # 개업 수
    "close_count",           # 폐업 수
    "closure_rate",          # 폐업률 (%)
    "운영_영업_개월_평균",    # 현재 운영 중인 가게 평균 영업 개월
    "폐업_영업_개월_평균",    # 폐업 가게 평균 영업 개월
    "rent_total",            # 임대료 (만원/m²)
]

# ── LabelEncoding 대상 컬럼 ──────────────────────────────
LABEL_COLS = ["dong_name", "SVC_INDUTY_CD_NM", "TRDAR_SE_CD_NM", "TRDAR_CD_NM"]


# ══════════════════════════════════════════════════════════
# 초기화: 모델 + LabelEncoder 로드 (모듈 임포트 시 1회 실행)
# ══════════════════════════════════════════════════════════

def _load_model():
    """저장된 LightGBM 모델을 pickle에서 불러오기"""
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def _build_encoders():
    """
    학습 데이터(model_v2_ready.csv)에서 LabelEncoder 재구성
    - 학습 시와 동일한 데이터로 fit → 동일한 정수 매핑 보장
    """
    df = pd.read_csv(DATA_PATH, encoding="utf-8")            # 학습 데이터 로드
    df = df.dropna(subset=["rent_total"])                    # 학습 시 동일하게 결측 제거

    encoders = {}
    for col in LABEL_COLS:
        le = LabelEncoder()
        le.fit(df[col].astype(str))                          # 전체 클래스로 fit
        encoders[col] = le
    return encoders


# 모듈 로드 시 1회만 초기화 (반복 호출해도 재로드 없음)
_model    = _load_model()
_encoders = _build_encoders()


# ══════════════════════════════════════════════════════════
# 핵심 함수: predict_revenue()
# ══════════════════════════════════════════════════════════

def predict_revenue(district_data: dict) -> int:
    """
    상권 정보를 받아 월매출 추정값을 반환하는 함수.

    Parameters
    ----------
    district_data : dict
        아래 키를 포함하는 딕셔너리:
        - STDR_YYQU_CD       : 기준 년분기 코드 (int, 예: 20241)
        - TRDAR_SE_CD_NM     : 상권 구분명 (str)
        - TRDAR_CD_NM        : 상권명 (str)
        - SVC_INDUTY_CD_NM   : 업종명 (str)
        - dong_name          : 행정동명 (str)
        - TOT_FLPOP_CO       : 총 유동인구 수 (int/float)
        - store_count        : 점포 수 (int/float)
        - open_count         : 개업 수 (int/float)
        - close_count        : 폐업 수 (int/float)
        - closure_rate       : 폐업률 % (float)
        - 운영_영업_개월_평균 : 운영 중 가게 평균 영업 개월 (int/float)
        - 폐업_영업_개월_평균 : 폐업 가게 평균 영업 개월 (int/float)
        - rent_total         : 임대료 (int/float)

    Returns
    -------
    int
        추정 월매출 (원 단위)
    """

    # ── 입력 dict → DataFrame 변환 (컬럼 순서 고정) ────────
    row = {col: [district_data.get(col)] for col in FEATURE_COLS}
    df_input = pd.DataFrame(row)                             # 1행짜리 DataFrame 생성

    # ── LabelEncoding 적용 ──────────────────────────────────
    for col in LABEL_COLS:
        le      = _encoders[col]
        raw_val = str(df_input[col].iloc[0])                 # 입력값 문자열 변환

        if raw_val in le.classes_:
            # 학습 데이터에 있는 값 → 정상 인코딩
            df_input[col] = le.transform([raw_val])
        else:
            # 학습 데이터에 없는 unknown 값 → 0번 클래스로 fallback
            print(f"  [경고] '{col}'의 값 '{raw_val}'이 학습 데이터에 없음 "
                  f"→ fallback: '{le.classes_[0]}'")
            df_input[col] = 0                                # unknown은 0번 클래스로 대체

    # ── 모델 예측 ───────────────────────────────────────────
    prediction = _model.predict(df_input)[0]                 # LightGBM 예측값 (float)
    result     = max(0, int(round(prediction)))              # 음수 방지 후 정수 변환

    return result


# ══════════════════════════════════════════════════════════
# 출력 2: calculate_bep()  — BEP 월수 계산
# ══════════════════════════════════════════════════════════

def calculate_bep(revenue: int, monthly_rent: int, initial_investment: int) -> int:
    """
    손익분기점(BEP)까지 걸리는 월수를 계산하는 함수.

    공식:
        월고정비   = monthly_rent + revenue × 0.3
        월순이익   = revenue - 월고정비
        bep_months = initial_investment / 월순이익

    Parameters
    ----------
    revenue            : 추정 월매출 (원)
    monthly_rent       : 월 임대료 (원)
    initial_investment : 초기 투자금 (원)

    Returns
    -------
    int
        BEP 도달 월수. 월순이익이 0 이하이면 999 반환.
    """

    monthly_fixed_cost = monthly_rent + int(revenue * 0.3)   # 월고정비 = 임대료 + 매출의 30%
    monthly_profit     = revenue - monthly_fixed_cost         # 월순이익 = 월매출 - 월고정비

    if monthly_profit <= 0:
        # 월순이익이 없으면 BEP 도달 불가 → 999 반환
        return 999

    bep = initial_investment / monthly_profit                 # 초기투자금 / 월순이익
    return int(bep) + (1 if bep % 1 > 0 else 0)             # 소수점 올림 처리 (천장 함수)


# ══════════════════════════════════════════════════════════
# 출력 3: calc_monthly_projection()  — 12개월 흐름 계산
# ══════════════════════════════════════════════════════════

def calc_monthly_projection(
    revenue: int,
    monthly_rent: int,
    initial_investment: int,
) -> list:
    """
    12개월 매출 흐름 및 누적 수익을 계산하는 함수.

    매출 가중치:
        1개월차: revenue × 0.6  (초기 안착 기간)
        2개월차: revenue × 0.8  (성장 기간)
        3~12개월차: revenue × 1.0 (안정 운영)

    누적수익 = 월별 (월매출 - 월고정비) 합산 - 초기투자금

    Parameters
    ----------
    revenue            : 추정 월매출 (원)
    monthly_rent       : 월 임대료 (원)
    initial_investment : 초기 투자금 (원)

    Returns
    -------
    list of dict
        [{"month": int, "revenue": int, "cumulative_profit": int}, ...]
    """

    # 월별 매출 가중치 정의
    weights = [0.6, 0.8] + [1.0] * 10                        # 1개월=0.6, 2개월=0.8, 3~12=1.0

    monthly_fixed_cost = monthly_rent + int(revenue * 0.3)   # 월고정비 (매월 동일)
    cumulative = 0                                            # 누적 순이익 초기화
    projection = []                                           # 결과 리스트

    for month, weight in enumerate(weights, start=1):
        monthly_revenue = int(revenue * weight)               # 해당 월 매출 (가중치 적용)
        monthly_net     = monthly_revenue - monthly_fixed_cost # 해당 월 순이익
        cumulative     += monthly_net                         # 누적 순이익 업데이트
        cumulative_profit = cumulative - initial_investment   # 누적수익 = 누적순이익 - 초기투자금

        projection.append({
            "month":             month,                       # 월차
            "revenue":           monthly_revenue,             # 해당 월 매출 (원)
            "cumulative_profit": int(cumulative_profit),      # 누적 수익 (원, 음수=미회수)
        })

    return projection


# ══════════════════════════════════════════════════════════
# 출력 4: calc_location_score()  — 상권등급 점수 (0~100)
# ══════════════════════════════════════════════════════════

def calc_location_score(tot_flpop_co: float, store_count: float, closure_rate: float) -> int:
    """
    상권 입지 등급 점수를 계산하는 함수 (0~100점).

    공식:
        유동인구점수 = min(TOT_FLPOP_CO / 5,000,000 × 100, 100)
        경쟁점수     = max(100 - store_count × 3, 0)
        폐업점수     = max(100 - closure_rate × 10, 0)
        최종점수     = int(유동인구×0.4 + 경쟁×0.3 + 폐업×0.3)

    Parameters
    ----------
    tot_flpop_co : 총 유동인구 수
    store_count  : 주변 점포 수
    closure_rate : 폐업률 (%)

    Returns
    -------
    int
        상권 입지 점수 (0~100)
    """

    pop_score  = min(tot_flpop_co / 5_000_000 * 100, 100)   # 유동인구 점수 (5백만 기준 100점)
    comp_score = max(100 - store_count * 3, 0)               # 경쟁 점수 (점포 많을수록 낮음)
    clos_score = max(100 - closure_rate * 10, 0)             # 폐업 점수 (폐업률 높을수록 낮음)

    final = int(pop_score * 0.4 + comp_score * 0.3 + clos_score * 0.3)  # 가중 합산
    return final


# ══════════════════════════════════════════════════════════
# 출력 5: calc_survival_probability()  — 12개월 생존확률 (0~1)
# ══════════════════════════════════════════════════════════

def calc_survival_probability(closure_rate: float) -> float:
    """
    12개월 생존확률을 계산하는 함수 (0.0~1.0).

    공식:
        survival = round(max(0.0, min(1.0, 1 - closure_rate / 100)), 2)

    Parameters
    ----------
    closure_rate : 폐업률 (%)

    Returns
    -------
    float
        생존확률 (0.0~1.0, 소수점 둘째 자리)
    """

    survival = round(max(0.0, min(1.0, 1 - closure_rate / 100)), 2)  # 0~1 범위 클리핑
    return survival


# ══════════════════════════════════════════════════════════
# 출력 6: calc_shap_explanation()  — SHAP 피처 기여도 상위 5개
# ══════════════════════════════════════════════════════════

def calc_shap_explanation(district_data: dict) -> list:
    """
    SHAP TreeExplainer로 각 피처가 예측값에 기여한 정도를 계산하는 함수.

    - shap.TreeExplainer: 트리 기반 모델 전용 고속 SHAP 계산기
    - shap_values[i]: i번째 피처가 예측값을 기준값 대비 얼마나 올리고/내렸는지 (원 단위)
    - 절댓값 기준 상위 5개 반환

    Parameters
    ----------
    district_data : dict
        predict_revenue() 와 동일한 입력 딕셔너리

    Returns
    -------
    list of dict
        [{"feature": str, "impact": float}, ...]
        impact 양수 = 예측값 상승 기여 / 음수 = 예측값 하락 기여
    """

    # ── 입력 전처리 (predict_revenue와 동일한 방식) ──────────
    row      = {col: [district_data.get(col)] for col in FEATURE_COLS}
    df_input = pd.DataFrame(row)                             # 1행 DataFrame 생성

    for col in LABEL_COLS:
        le      = _encoders[col]
        raw_val = str(df_input[col].iloc[0])
        if raw_val in le.classes_:
            df_input[col] = le.transform([raw_val])          # 정상 인코딩
        else:
            df_input[col] = 0                                # unknown → fallback 0번

    # ── SHAP TreeExplainer 생성 및 shap_values 계산 ─────────
    explainer  = shap.TreeExplainer(_model)                  # LightGBM 전용 TreeExplainer
    shap_vals  = explainer.shap_values(df_input)             # 피처별 SHAP 기여값 (shape: 1×13)

    # ── 피처별 기여도 Series 생성 ────────────────────────────
    shap_series = pd.Series(
        shap_vals[0],                                        # 첫 번째(유일한) 행의 SHAP 값
        index=FEATURE_COLS,
    )

    # ── 절댓값 기준 상위 5개 추출 ────────────────────────────
    top5 = shap_series.abs().sort_values(ascending=False).head(5).index

    result = [
        {
            "feature": feat,
            "impact":  float(round(shap_series[feat], 2)),   # numpy float → Python float 변환
        }
        for feat in top5
    ]
    return result


# ══════════════════════════════════════════════════════════
# 테스트 실행
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":

    # 테스트 입력값
    # 주의: TRDAR_CD_NM "망원동골목상권"은 학습 데이터에 없음
    #       → "망원역 1번"으로 대체 (망원동 지역 실제 상권명)
    test_input = {
        "dong_name":            "망원1동",        # 행정동명
        "SVC_INDUTY_CD_NM":     "커피-음료",      # 업종명
        "TRDAR_SE_CD_NM":       "골목상권",       # 상권 구분
        "TRDAR_CD_NM":          "망원역 1번",     # 실제 학습 데이터 상권명으로 수정
        "STDR_YYQU_CD":         20241,            # 2024년 1분기
        "TOT_FLPOP_CO":         2400000,          # 총 유동인구
        "store_count":          12,               # 점포 수
        "open_count":           3,                # 개업 수
        "close_count":          2,                # 폐업 수
        "closure_rate":         3.2,              # 폐업률 (%)
        "운영_영업_개월_평균":   85,               # 운영 중 가게 평균 영업 개월
        "폐업_영업_개월_평균":   45,               # 폐업 가게 평균 영업 개월
        "rent_total":           86000,            # 임대료 (만원/m²)
        # BEP / 투영 계산용 추가 입력값
        "initial_investment":   150000000,        # 초기 투자금 (1억 5천만 원)
        "monthly_rent":         3500000,          # 월 임대료 (350만 원)
    }

    SEP = "=" * 55

    # ── 출력 1: 월매출 예측 ─────────────────────────────────
    revenue = predict_revenue(test_input)                    # 모델 예측 실행

    print(SEP)
    print("출력 1. 추정 월매출")
    print(SEP)
    print(f"  행정동   : {test_input['dong_name']}")
    print(f"  업종     : {test_input['SVC_INDUTY_CD_NM']}")
    print(f"  상권     : {test_input['TRDAR_CD_NM']}")
    print(f"  분기     : {test_input['STDR_YYQU_CD']}")
    print()
    print(f"  월매출   : {revenue:>15,} 원")                 # 추정 월매출
    print(f"  (약 {revenue/1_000_000:.1f}백만원)")

    # ── 출력 2: BEP 월수 ────────────────────────────────────
    monthly_fixed = test_input["monthly_rent"] + int(revenue * 0.3)  # 월고정비 계산
    monthly_net   = revenue - monthly_fixed                           # 월순이익

    bep = calculate_bep(
        revenue            = revenue,
        monthly_rent       = test_input["monthly_rent"],
        initial_investment = test_input["initial_investment"],
    )

    print()
    print(SEP)
    print("출력 2. BEP (손익분기점)")
    print(SEP)
    print(f"  초기 투자금    : {test_input['initial_investment']:>15,} 원")
    print(f"  월 임대료      : {test_input['monthly_rent']:>15,} 원")
    print(f"  월 고정비      : {monthly_fixed:>15,} 원  (임대료 + 매출×30%)")
    print(f"  월 순이익      : {monthly_net:>15,} 원  (월매출 - 월고정비)")
    print()
    if bep == 999:
        print(f"  BEP 월수       : {'999':>15}  ← 월순이익 ≤ 0, BEP 도달 불가")
    else:
        print(f"  BEP 월수       : {bep:>15} 개월  (약 {bep/12:.1f}년)")  # BEP 도달 월수

    # ── 출력 3: 12개월 흐름 ─────────────────────────────────
    projection = calc_monthly_projection(
        revenue            = revenue,
        monthly_rent       = test_input["monthly_rent"],
        initial_investment = test_input["initial_investment"],
    )

    print()
    print(SEP)
    print("출력 3. 12개월 매출 흐름")
    print(SEP)
    print(f"  {'월차':>4}  {'월 매출':>15}  {'누적 수익':>18}  비고")
    print("  " + "-" * 50)
    for p in projection:
        m   = p["month"]
        rev = p["revenue"]
        cum = p["cumulative_profit"]

        # 초기 가중치 안내 표시
        if   m == 1: note = "(×0.6 초기 안착)"
        elif m == 2: note = "(×0.8 성장)"
        else:        note = ""

        # 누적수익 부호에 따라 미회수/회수 표시
        status = "▶ BEP 도달" if cum >= 0 and projection[m-2]["cumulative_profit"] < 0 \
                 else ("미회수" if cum < 0 else "")

        print(f"  {m:>4}월  {rev:>15,}  {cum:>18,}  {note} {status}")

    print(SEP)

    # ── 출력 4: 상권등급 점수 ────────────────────────────────
    location_score = calc_location_score(
        tot_flpop_co = test_input["TOT_FLPOP_CO"],           # 총 유동인구
        store_count  = test_input["store_count"],             # 점포 수
        closure_rate = test_input["closure_rate"],            # 폐업률
    )

    # 세부 점수 계산 (출력용)
    pop_score  = min(test_input["TOT_FLPOP_CO"] / 5_000_000 * 100, 100)  # 유동인구 세부점수
    comp_score = max(100 - test_input["store_count"] * 3, 0)              # 경쟁 세부점수
    clos_score = max(100 - test_input["closure_rate"] * 10, 0)            # 폐업 세부점수

    print()
    print(SEP)
    print("출력 4. 상권 입지 점수 (0~100)")
    print(SEP)
    print(f"  유동인구 점수 : {pop_score:>6.1f}점  (유동인구 {test_input['TOT_FLPOP_CO']:,}명 기준)")
    print(f"  경쟁 점수     : {comp_score:>6.1f}점  (점포 수 {test_input['store_count']}개 기준)")
    print(f"  폐업 점수     : {clos_score:>6.1f}점  (폐업률 {test_input['closure_rate']}% 기준)")
    print(f"  ─────────────────────────────────────")
    print(f"  최종 입지 점수: {location_score:>6}점  (유동×0.4 + 경쟁×0.3 + 폐업×0.3)")

    # ── 출력 5: 12개월 생존확률 ──────────────────────────────
    survival = calc_survival_probability(test_input["closure_rate"])  # 생존확률 계산

    print()
    print(SEP)
    print("출력 5. 12개월 생존확률 (0.0~1.0)")
    print(SEP)
    print(f"  폐업률        : {test_input['closure_rate']}%")
    print(f"  생존확률      : {survival:.2f}  ({survival*100:.0f}%)")  # 소수/백분율 동시 표시
    print(SEP)

    # ── 출력 6: SHAP 피처 기여도 상위 5개 ───────────────────
    shap_result = calc_shap_explanation(test_input)          # SHAP 계산 실행

    print()
    print(SEP)
    print("출력 6. SHAP 피처 기여도 상위 5개")
    print(SEP)
    print(f"  {'순위':<4}  {'피처명':<35}  {'기여도(원)':>18}  방향")
    print("  " + "-" * 62)
    for rank, item in enumerate(shap_result, 1):
        impact   = item["impact"]
        direction = "▲ 매출 상승" if impact > 0 else "▼ 매출 하락"  # 기여 방향 표시
        print(f"  {rank:<4}  {item['feature']:<35}  {impact:>18,.2f}  {direction}")
    print(SEP)
