"""
lstm_predict.py
- 학습된 SalesLSTM 모델로 향후 4분기 매출 예측
- 입력: 동명 + 최근 4분기 실제 매출 (원 단위)
- 출력: 다음 4분기 예측 매출 (원 단위)
- predict.py 의 monthly_projection 교체 용도
"""

import pickle
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

# ── 경로 설정 ────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent                               # models/ 폴더 기준
MODEL_PATH   = BASE_DIR / "lstm_model.pt"                          # LSTM 가중치 파일
SCALER_PATH  = BASE_DIR / "lstm_scaler_all.pkl"                    # MinMaxScaler 파일


# ══════════════════════════════════════════════════════════
# SalesLSTM 모델 클래스 (학습 시와 동일하게 재정의)
# ══════════════════════════════════════════════════════════
class SalesLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=32,
                 num_layers=1, output_size=4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,                              # 피처 수 (매출 1개)
            hidden_size = hidden_size,                             # 은닉 유닛 수
            num_layers  = num_layers,                              # LSTM 레이어 수
            batch_first = True,                                    # (batch, seq, feature)
        )
        self.fc = nn.Linear(hidden_size, output_size)              # FC: 32 → 4

    def forward(self, x):
        _, (hn, _) = self.lstm(x)                                  # LSTM 순전파
        return self.fc(hn[-1])                                     # 마지막 hidden → FC 출력


# ══════════════════════════════════════════════════════════
# 초기화: 모델 + scaler 로드 (모듈 임포트 시 1회 실행)
# ══════════════════════════════════════════════════════════
def _load_lstm():
    """저장된 LSTM 가중치를 로드하고 평가 모드로 설정"""
    m = SalesLSTM()
    m.load_state_dict(
        torch.load(MODEL_PATH, weights_only=True))                 # 가중치 로드
    m.eval()                                                       # 평가 모드 (드롭아웃 등 비활성화)
    return m


def _load_scaler():
    """MinMaxScaler 로드 (역정규화용)"""
    with open(SCALER_PATH, 'rb') as f:
        return pickle.load(f)


# 모듈 로드 시 1회 초기화
_model  = _load_lstm()
_scaler = _load_scaler()


# ══════════════════════════════════════════════════════════
# 핵심 함수: lstm_forecast()
# ══════════════════════════════════════════════════════════
def lstm_forecast(dong_name: str, recent_4q_sales: list) -> list:
    """
    최근 4분기 매출을 기반으로 다음 4분기 매출을 예측하는 함수.

    Parameters
    ----------
    dong_name       : 행정동 이름 (현재 버전에서는 참고용, 모델은 전체 통합)
    recent_4q_sales : 최근 4분기 매출 리스트 (원 단위, 오래된 순)
                      예: [2023Q1매출, 2023Q2매출, 2023Q3매출, 2023Q4매출]

    Returns
    -------
    list of int
        다음 4분기 예측 매출 (원 단위)
        [1분기예측, 2분기예측, 3분기예측, 4분기예측]
    """

    # ── 입력값 검증 ──────────────────────────────────────
    if len(recent_4q_sales) != 4:
        raise ValueError(f'recent_4q_sales 는 정확히 4개여야 합니다. '
                         f'(입력: {len(recent_4q_sales)}개)')     # 길이 오류 방지

    # ── 정규화: 원 단위 → 0~1 스케일 ────────────────────
    sales_np = np.array(recent_4q_sales, dtype=float).reshape(-1, 1)  # (4, 1) 배열
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                            # feature name 경고 억제
        sales_scaled = _scaler.transform(sales_np)                # scaler 기준으로 정규화

    # ── LSTM 입력 형식 변환: (1, 4, 1) FloatTensor ──────
    x_tensor = torch.FloatTensor(
        sales_scaled.reshape(1, 4, 1))                            # (batch=1, seq=4, feature=1)

    # ── 예측 실행 ────────────────────────────────────────
    with torch.no_grad():                                          # 기울기 계산 비활성화
        y_scaled = _model(x_tensor)                               # (1, 4) 정규화 예측값

    # ── 역정규화: 0~1 스케일 → 원 단위 복원 ─────────────
    y_np  = y_scaled.numpy().reshape(-1, 1)                       # (4, 1) 배열
    y_inv = _scaler.inverse_transform(y_np).flatten()             # 원 단위로 복원

    result = [max(0, int(round(v))) for v in y_inv]               # 음수 방지 + 정수 변환
    return result


# ══════════════════════════════════════════════════════════
# 테스트 실행
# ══════════════════════════════════════════════════════════
if __name__ == '__main__':

    # 망원1동 2023Q1~Q4 실제값을 입력으로 사용
    # (X_test 샘플 2의 입력 시퀀스와 동일)
    test_recent = [
        2_228_458_423,   # 2023Q1 실제 월매출
        2_383_268_254,   # 2023Q2 실제 월매출
        2_331_948_964,   # 2023Q3 실제 월매출
        1_979_479_242,   # 2023Q4 실제 월매출
    ]

    # 실제 정답 (2024Q1~Q4)
    actual_2024 = [
        1_907_880_481,   # 2024Q1 실제값
        2_059_668_268,   # 2024Q2 실제값
        1_926_511_351,   # 2024Q3 실제값
        1_664_690_225,   # 2024Q4 실제값
    ]

    SEP = '=' * 58
    print(SEP)
    print('lstm_forecast() 테스트 — 망원1동 커피-음료')
    print(SEP)
    print(f'  입력 (2023Q1~Q4):')
    for i, v in enumerate(test_recent, 1):
        print(f'    2023Q{i}: {v:,} 원')                          # 입력값 확인

    # 예측 실행
    forecast = lstm_forecast('망원1동', test_recent)               # 함수 호출

    print()
    print(f'  ┌──────────┬──────────────────┬──────────────────┬─────────┐')
    print(f'  │ 분기     │      실제값      │      예측값      │  오차율 │')
    print(f'  ├──────────┼──────────────────┼──────────────────┼─────────┤')
    for i, (actual, pred) in enumerate(zip(actual_2024, forecast), 1):
        err = abs(pred - actual) / actual * 100                    # 오차율 계산
        print(f'  │ 2024Q{i}   │ {actual:>16,} │ {pred:>16,} │ {err:>6.1f}% │')
    print(f'  └──────────┴──────────────────┴──────────────────┴─────────┘')

    # 평균 오차율
    mean_err = np.mean([abs(p - a) / a * 100
                        for a, p in zip(actual_2024, forecast)])   # MAPE 계산
    print()
    print(f'  평균 오차율 (MAPE): {mean_err:.1f}%')                # 모델 성능 요약
    print(SEP)
