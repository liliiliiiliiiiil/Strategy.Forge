"""운영 스캐너(Stock-Scanner) 판정 로직을 전 기간 패널에 옮긴 것.

Stock-Scanner를 import하지 않고 조건값과 판정 로직만 옮겼다. 기준 커밋은 config.yaml의
scanner.* 에 적혀 있다. 원본 대응:

  _is_etf              ← scanner_kr._is_etf (ETF_PREFIXES / ETF_KEYWORDS 그대로)
  kr_universe_new      ← scanner_kr._get_candidates + _get_top_tickers (fb671bb~)
  kr_universe_old      ← scanner_kr._get_top_tickers (a048d6e, 거래량 순위 페이지 → 거래대금 정렬)
  us_universe          ← scanner_us._get_volume_rank (Close × Volume 상위 50)
  candidates           ← scan_market / scan_us 의 52주 고가 비율 + _is_uptrend

판정은 날짜 D의 종가까지로만 한다 (운영 스캐너가 장 마감 후 D 데이터로 도는 것과 같다).
"""
import re

import numpy as np
import pandas as pd

ETF_PREFIXES = [
    "KODEX", "TIGER", "ARIRANG", "KBSTAR", "HANARO", "KOSEF",
    "TREX", "SOL ", "ACE ", "PLUS ", "RISE ", "TIMEFOLIO",
    "SMART", "1Q ", "KoAct", "HANAW", "KIWOOM",
]
ETF_KEYWORDS = [
    "ETF", "ETN", "인버스", "레버리지", "선물", "혼합",
    "원유", "WTI", "나스닥", "S&P",
]

# 재현 검증 구간(~2026-09-18)에 NASDAQ100 위키 수집이 매번 실패해 쓰인 폴백 목록 (1c58ddf)
NASDAQ100_CORE_OLD = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "AVGO", "TSLA", "COST",
    "NFLX", "AMD", "ADBE", "CSCO", "QCOM", "TXN", "INTU", "AMAT", "MU", "ISRG",
    "LRCX", "KLAC", "SNPS", "CDNS", "REGN", "VRTX", "GILD", "IDXX", "DXCM", "PANW",
    "CRWD", "FTNT", "MRVL", "MCHP", "ADI", "NXPI", "ASML", "ON", "ZS", "OKTA",
    "TEAM", "WDAY", "DDOG", "MNST", "KDP", "MDLZ", "PEP", "HON", "FAST", "PAYX",
    "CTAS", "ODFL", "VRSK", "CPRT", "ROST", "PCAR", "LULU", "SBUX", "BKNG", "ABNB",
    "AZN", "MELI", "PDD", "JD", "BIDU", "NTES", "WBD", "CMCSA", "EA", "TTWO",
    "MAR", "PYPL", "MDB", "ROP", "BIIB", "ALGN", "BMRN", "ILMN", "ARM", "PLTR",
    "COIN", "UBER", "DASH", "ZM", "SNOW", "RBLX", "APP", "CEG", "NBIS", "WDC",
    "STX", "COHR", "CIEN", "GLW", "NTAP", "DELL", "HPE", "PSTG", "NET", "NOW",
]


def _is_etf(code: str, name: str, end_type: str = "") -> bool:
    """scanner_kr._is_etf 그대로. KRX 데이터에는 ETF가 없어 사실상 코드·이름 규칙만 걸린다.
    종목명은 현재 이름이라 과거 시점과 다를 수 있다."""
    if end_type and end_type.lower() != "stock":
        return True
    if not re.fullmatch(r"\d{6}", str(code)):
        return True
    if str(code).startswith("5"):
        return True
    up = name.upper()
    if any(up.startswith(k.upper()) for k in ETF_PREFIXES):
        return True
    if any(k in name for k in ETF_KEYWORDS):
        return True
    return False


def non_etf_codes(codes, names: pd.Series) -> list:
    return [c for c in codes if not _is_etf(c, str(names.get(c, "")))]


def _top_n_mask(score: pd.DataFrame, n: int) -> pd.DataFrame:
    """행마다 score 상위 n (score가 NaN·0 이하인 칸 제외)."""
    s = score.where(score > 0)
    return s.rank(axis=1, ascending=False, method="first") <= n


# ── 유니버스 ────────────────────────────────────────────────
def kr_universe_new(P: dict, market: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """시장별 시가총액 상위 candidate_pool(ETF 제외) → 그중 당일 거래대금 상위 top_volume_rank.
    값은 거래대금 순위(1~50), 유니버스 밖은 NaN."""
    out = pd.DataFrame(np.nan, index=market.index, columns=market.columns)
    for m in ("KOSPI", "KOSDAQ"):
        in_m = market == m
        pool = _top_n_mask(P["mcap"].where(in_m), cfg["candidate_pool"])
        tv = P["value"].where(pool & (P["value"] > 0))
        rank = tv.rank(axis=1, ascending=False, method="first")
        out = out.where(~(rank <= cfg["top_volume_rank"]), rank)
    return out


def kr_universe_old(P: dict, market: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """네이버 거래량 순위 페이지(sise_quant)에서 ETF 제외 old_volume_pool개 → 거래대금 정렬 상위 50.

    근사: 원 코드는 100행 페이지를 넘기며 ETF 제외 종목이 150개 이상 모이면 멈춘다. 몇 개에서
    멈췄는지는 그날 ETF 비중에 따라 150~200개 사이로 달라지고, KRX 데이터에 ETF가 없어 알 수
    없다. 여기서는 최소치 150개로 둔다.
    """
    out = pd.DataFrame(np.nan, index=market.index, columns=market.columns)
    for m in ("KOSPI", "KOSDAQ"):
        in_m = market == m
        pool = _top_n_mask(P["volume_raw"].where(in_m), cfg["old_volume_pool"])
        tv = P["value"].where(pool & (P["value"] > 0))
        rank = tv.rank(axis=1, ascending=False, method="first")
        out = out.where(~(rank <= cfg["top_volume_rank"]), rank)
    return out


def us_universe(close_raw: pd.DataFrame, volume: pd.DataFrame, tickers, cfg: dict) -> pd.DataFrame:
    """고정 티커 집합 안에서 당일 비수정 Close × Volume 상위 50. 값은 순위."""
    cols = [t for t in tickers if t in close_raw.columns]
    tv = (close_raw[cols] * volume[cols])
    tv = tv.where((close_raw[cols] > 0) & (volume[cols] > 0))
    rank = tv.rank(axis=1, ascending=False, method="first")
    return rank.where(rank <= cfg["top_volume_rank"])


# ── 52주 고가 비율 + 정배열 ─────────────────────────────────
def _uptrend(close: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ma_s = close.rolling(cfg["ma_short"], min_periods=cfg["ma_short"]).mean()
    ma_m = close.rolling(cfg["ma_mid"], min_periods=cfg["ma_mid"]).mean()
    ma_l = close.rolling(cfg["ma_long"], min_periods=cfg["ma_long"]).mean()
    passed = ((ma_s > ma_m).astype(int) + (ma_m > ma_l).astype(int) + (close > ma_l).astype(int))
    return passed >= cfg["uptrend_min_pass"]


def kr_metrics(close: pd.DataFrame, cfg: dict) -> dict:
    """네이버 차트 count=260: 거래정지일 포함 최근 260행. 상장 후 행이 모자라면 있는 만큼."""
    n = cfg["kr_history_rows"]
    rows = close.notna().cumsum().clip(upper=n).where(close.notna())
    high = close.rolling(n, min_periods=1).max()
    return {"rows": rows, "high": high, "ratio": close / high, "uptrend": _uptrend(close, cfg)}


def us_metrics(close: pd.DataFrame, cfg: dict) -> dict:
    """yfinance period='1y': 달력 1년 창의 수정종가. MA는 창 안에 120행 이상 있어
    전체 시계열 rolling과 같다."""
    win = f"{cfg['us_history_period_days'] + 1}D"
    rows = close.notna().astype(float).rolling(win).sum().where(close.notna())
    high = close.rolling(win, min_periods=1).max()
    return {"rows": rows, "high": high, "ratio": close / high, "uptrend": _uptrend(close, cfg)}


def candidates(universe: pd.DataFrame, met: dict, cfg: dict) -> pd.DataFrame:
    """scan_market의 판정 순서 그대로: 60행 미만 스킵 → 비율 범위 → (130행 이상이면) 정배열."""
    ok_rows = met["rows"] >= cfg["min_rows"]
    in_range = (met["ratio"] >= cfg["high_52w_min_ratio"]) & (met["ratio"] <= cfg["high_52w_max_ratio"])
    trend_ok = (met["rows"] < cfg["min_data_days"]) | met["uptrend"]
    uni = universe.reindex_like(met["ratio"]).notna()
    return uni & ok_rows & in_range & trend_ok
