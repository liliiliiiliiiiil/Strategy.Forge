"""SOXX Fear & Greed 지표 6개(Put/Call 제외) → 252일 롤링 백분위 → 동일가중 합성.

모든 지표는 "클수록 탐욕"이 되도록 부호를 맞춘다.
가격은 yfinance auto_adjust로 매번 새로 받는다(2026-11-05 SOXX 3:1 분할 예정 → 캐시 재사용 금지).
구성종목은 현재 스냅샷(holdings_*.csv)으로 과거를 계산한다 → 생존자 편향.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HERE = Path(__file__).parent
HOLDINGS_URL = "https://www.ishares.com/us/products/239705/ishares-phlx-semiconductor-etf/latest-holdings.csv"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"}

WINDOW = 252          # 백분위 창, 52주 신고/신저 창
MIN_NAMES = 10        # Strength/Breadth 분모가 이보다 작으면 지표 비움
INDICATORS = ["momentum", "strength", "breadth", "volatility", "safe_haven", "junk_bond"]
LABELS = [(0, 24, "극단적 공포"), (25, 44, "공포"), (45, 55, "중립"), (56, 75, "탐욕"), (76, 100, "극단적 탐욕")]


def parse_holdings(text: str) -> list[str]:
    df = pd.read_csv(io.StringIO(text), skiprows=9)
    return df.loc[df["Asset Class"] == "Equity", "Ticker"].astype(str).tolist()


def fetch_holdings() -> list[str]:
    r = requests.get(HOLDINGS_URL, headers=UA, timeout=30)
    r.raise_for_status()
    return parse_holdings(r.text)


def fetch_closes(tickers: list[str], start: str = "2000-01-01") -> pd.DataFrame:
    df = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=True)["Close"]
    return df.dropna(how="all")


def raw_indicators(px: pd.DataFrame, members: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """원시 지표(탐욕 방향) 와 Strength/Breadth 분모 종목 수. index = SOXX 거래일."""
    soxx = px["SOXX"].dropna()
    idx = soxx.index
    # yfinance가 가끔 하루치 종가를 빠뜨림(예: 2026-09-22, 14종목) → 252일 창 전체가 NaN이 되지 않게
    # 상장 이후의 빈칸만 직전 종가로 채운다(최대 5일). 상장 전 구간은 NaN 유지.
    px = px.reindex(idx).ffill(limit=5).where(px.reindex(idx).bfill().notna())
    stocks = px[[t for t in members if t in px.columns]]

    out = pd.DataFrame(index=idx)
    out["momentum"] = soxx / soxx.rolling(125, min_periods=125).mean() - 1

    hi = stocks.rolling(WINDOW, min_periods=WINDOW).max()
    lo = stocks.rolling(WINDOW, min_periods=WINDOW).min()
    n52 = hi.notna().sum(axis=1)
    net = (stocks >= hi).sum(axis=1) - (stocks <= lo).sum(axis=1)
    out["strength"] = (net / n52).where(n52 >= MIN_NAMES)

    ma50 = stocks.rolling(50, min_periods=50).mean()
    n50 = ma50.notna().sum(axis=1)
    out["breadth"] = ((stocks > ma50).sum(axis=1) / n50).where(n50 >= MIN_NAMES)

    vol20 = np.log(soxx).diff().rolling(20, min_periods=20).std() * np.sqrt(252)
    out["volatility"] = -(vol20 / vol20.rolling(50, min_periods=50).mean())

    out["safe_haven"] = soxx.pct_change(20, fill_method=None) - px["TLT"].pct_change(20, fill_method=None)
    out["junk_bond"] = (px["HYG"] / px["IEF"]).pct_change(20, fill_method=None)

    denom = pd.DataFrame({"strength_n": n52, "breadth_n": n50}, index=idx)
    return out, denom


def rolling_percentile(s: pd.Series, window: int = WINDOW) -> pd.Series:
    """당일 포함 window일 안에서 당일 값의 백분위(0~100). 창이 꽉 찼을 때만."""
    r = s.rolling(window, min_periods=window).rank(method="average")
    return (r - 1) / (window - 1) * 100


def composite(raw: pd.DataFrame) -> pd.DataFrame:
    """지표별 백분위 + 합성 점수(사용 가능한 지표의 단순 평균) + 사용 지표 수."""
    pct = raw.apply(lambda s: rolling_percentile(s.dropna()).reindex(raw.index))
    pct["score"] = pct[INDICATORS].mean(axis=1)
    pct["n_used"] = pct[INDICATORS].notna().sum(axis=1)
    return pct


def label(score: float) -> str | None:
    if pd.isna(score):
        return None
    s = int(round(score))
    return next(name for lo, hi, name in LABELS if lo <= s <= hi)
