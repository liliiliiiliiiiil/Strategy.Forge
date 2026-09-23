"""RS 점수(1~99). 국장·미장이 같은 코드를 쓴다.

공식은 rs-screener-us-와 같은 pct_rank(2*r63 + r126 + r189 + r252)이고, 엔진의
`indicators.rs_score(version="A")`가 바로 그 식이다(엔진 테스트 test_a_matches_existing_screener로
고정). 백분위 스케일(rank(pct) * 98 + 1, 반올림)도 `indicators.pct_rank`가 같다.

rs-screener와 다른 점 하나: rs-screener는 1년치 데이터만 받아 r252가 모자라면 기간을 줄여
계산하지만, 엔진은 252거래일이 없으면 NaN을 낸다. 과거 전 구간을 다루는 이번 연구에서는
상장 초기 종목이 짧은 구간 수익률로 순위를 다투지 않도록 엔진 쪽을 따른다.
"""
import pandas as pd

from common import tfb


def rs_percentile(close: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """날짜(행)마다 pool=True인 종목끼리 매긴 RS 백분위. 그날까지의 종가만 쓴다.

    close: index=거래일, columns=종목 (수정종가)
    pool:  같은 모양의 불리언 — 그날 비교 대상 종목
    """
    return tfb.indicators().rs_percentile(close, pool, version="A")
