"""
CSV 파일 일괄 분석 스크립트
- 대상 폴더: data/processed/
- 출력 파일: data_analysis_report.txt
"""

import os
import pandas as pd
from pathlib import Path

# ── 경로 설정 ──────────────────────────────────────────────
BASE_DIR = Path(__file__).parent                         # 스크립트 위치 기준
CSV_DIR  = BASE_DIR / "data" / "processed"               # CSV 파일 폴더
OUTPUT   = BASE_DIR / "data_analysis_report.txt"         # 결과 저장 파일

# ── CSV 파일 목록 수집 ─────────────────────────────────────
csv_files = sorted(CSV_DIR.glob("*.csv"))                # 알파벳순 정렬
print(f"총 {len(csv_files)}개 파일 발견")

# ── 데이터 타입 분류 함수 ──────────────────────────────────
def classify_dtype(series: pd.Series) -> str:
    """pandas dtype을 한국어 분류로 변환"""
    dtype = series.dtype
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "날짜"
    # object 타입 중 날짜 패턴 감지 시도
    if dtype == object:
        sample = series.dropna().head(5)
        try:
            pd.to_datetime(sample, format="%Y%m%d", errors="raise")
            return "날짜(문자형)"
        except Exception:
            pass
        try:
            pd.to_datetime(sample, errors="raise")
            return "날짜(문자형)"
        except Exception:
            pass
        return "문자"
    if pd.api.types.is_numeric_dtype(dtype):
        return "숫자"
    return str(dtype)

# ── 파일 분석 결과 수집 ────────────────────────────────────
results = []   # 각 파일의 분석 딕셔너리를 담을 리스트

for csv_path in csv_files:
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")     # UTF-8 우선 시도
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="cp949")     # 한글 인코딩 재시도

    col_info = []
    for col in df.columns:
        col_info.append({
            "컬럼명":   col,
            "타입":     classify_dtype(df[col]),          # 분류된 타입
            "결측치":   int(df[col].isna().sum()),         # NaN 개수
            "샘플값":   df[col].dropna().head(2).tolist(), # 결측 제외 샘플 2개
        })

    results.append({
        "파일명":   csv_path.name,
        "행수":     len(df),
        "열수":     len(df.columns),
        "컬럼목록": list(df.columns),
        "컬럼정보": col_info,
        "총결측치": int(df.isna().sum().sum()),            # 파일 전체 결측치 합계
    })
    print(f"  완료: {csv_path.name}  ({len(df)}행 × {len(df.columns)}열)")

# ── 키워드 기반 파일 분류 함수 ────────────────────────────
def files_by_keyword(keyword_list, search_in="파일명"):
    """파일명에 키워드가 포함된 파일 필터링"""
    matched = []
    for r in results:
        target = r["파일명"].lower() if search_in == "파일명" else ""
        if any(kw.lower() in target for kw in keyword_list):
            matched.append(r["파일명"])
    return matched

def files_with_col_suffix(suffix: str):
    """특정 접미사로 끝나는 컬럼을 가진 파일 목록"""
    matched = []
    for r in results:
        cols_matched = [c for c in r["컬럼목록"] if c.upper().endswith(suffix.upper())]
        if cols_matched:
            matched.append((r["파일명"], cols_matched))
    return matched

# ── 분류별 파일 목록 사전 계산 ────────────────────────────
category_map = {
    "월매출 관련":          files_by_keyword(["sales", "매출", "trdar"]),
    "임대료 관련":          files_by_keyword(["rent"]),
    "유동인구 관련":        files_by_keyword(["floating", "living", "pop"]),
    "폐업률 관련":          files_by_keyword(["change", "close", "폐업"]),
    "시계열(날짜/분기) 관련": files_by_keyword(["timeseries", "trend"]),
}

amt_files  = files_with_col_suffix("AMT")   # _AMT로 끝나는 컬럼
co_files   = files_with_col_suffix("CO")    # _CO로 끝나는 컬럼

# ══════════════════════════════════════════════════════════
# TXT 파일 작성 시작
# ══════════════════════════════════════════════════════════
with open(OUTPUT, "w", encoding="utf-8") as f:

    def w(line=""):
        f.write(line + "\n")

    # ── 헤더 ──────────────────────────────────────────────
    w("=" * 70)
    w("  CSV 파일 일괄 분석 보고서")                        # 보고서 제목
    w(f"  대상 폴더 : {CSV_DIR}")
    w(f"  파일 수   : {len(results)}개")
    w("=" * 70)
    w()

    # ────────────────────────────────────────────────────
    # 섹션 1. 전체 파일 목록 및 shape 요약표
    # ────────────────────────────────────────────────────
    w("[ 섹션 1 ] 전체 파일 목록 및 shape 요약표")          # 섹션 제목
    w("-" * 70)
    w(f"{'No.':<5} {'파일명':<45} {'행수':>7} {'열수':>5} {'총결측치':>9}")
    w("-" * 70)
    for i, r in enumerate(results, 1):
        w(f"{i:<5} {r['파일명']:<45} {r['행수']:>7,} {r['열수']:>5} {r['총결측치']:>9,}")
        # 각 파일의 기본 통계를 한 줄로 요약
    w("-" * 70)
    w()

    # ────────────────────────────────────────────────────
    # 섹션 2. 파일별 상세 분석
    # ────────────────────────────────────────────────────
    w("[ 섹션 2 ] 파일별 상세 분석")                        # 섹션 제목
    w()

    for i, r in enumerate(results, 1):
        w("=" * 70)
        w(f"  [{i:02d}] 파일명  : {r['파일명']}")           # 파일명
        w(f"       Shape   : {r['행수']:,}행 × {r['열수']}열")  # 데이터 크기
        w(f"       총결측치 : {r['총결측치']:,}개")           # 파일 전체 결측치 합
        w("=" * 70)

        # 컬럼 헤더 출력
        w(f"  {'컬럼명':<35} {'타입':<12} {'결측치':>7}  샘플값 (최대 2개)")
        w("  " + "-" * 66)

        for ci in r["컬럼정보"]:
            sample_str = str(ci["샘플값"])[:40]            # 샘플값 최대 40자 표시
            w(f"  {ci['컬럼명']:<35} {ci['타입']:<12} {ci['결측치']:>7}  {sample_str}")
            # 컬럼별 타입·결측치·샘플값 한 줄 표시
        w()

    # ────────────────────────────────────────────────────
    # 섹션 3. 카테고리별 관련 파일 요약
    # ────────────────────────────────────────────────────
    w("=" * 70)
    w("[ 섹션 3 ] 카테고리별 관련 파일 요약")               # 섹션 제목
    w("=" * 70)
    w()

    # 3-1. 키워드 기반 카테고리
    for category, file_list in category_map.items():
        w(f"▶ {category} 파일 ({len(file_list)}개)")        # 카테고리명 및 파일 수
        if file_list:
            for fn in file_list:
                w(f"    - {fn}")                            # 해당 파일명 출력
        else:
            w("    (해당 파일 없음)")                        # 매칭 없을 경우
        w()

    # 3-2. AMT로 끝나는 컬럼을 가진 파일
    w(f"▶ 'AMT'로 끝나는 컬럼이 있는 파일 ({len(amt_files)}개)")
    if amt_files:
        for fn, cols in amt_files:
            w(f"    - {fn}")                                # 파일명
            w(f"      컬럼: {', '.join(cols)}")             # 해당 컬럼 목록
    else:
        w("    (해당 파일 없음)")
    w()

    # 3-3. CO로 끝나는 컬럼을 가진 파일
    w(f"▶ 'CO'로 끝나는 컬럼이 있는 파일 ({len(co_files)}개)")
    if co_files:
        for fn, cols in co_files:
            w(f"    - {fn}")                                # 파일명
            w(f"      컬럼: {', '.join(cols)}")             # 해당 컬럼 목록
    else:
        w("    (해당 파일 없음)")
    w()

    w("=" * 70)
    w("  분석 완료")                                        # 보고서 끝
    w("=" * 70)

print(f"\n보고서 저장 완료 → {OUTPUT}")
