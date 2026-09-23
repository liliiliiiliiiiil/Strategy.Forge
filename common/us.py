"""미장 데이터: yfinance 일봉을 받아 data/us/에 캐시한다.

유니버스는 **현재** S&P500 + NASDAQ100 구성종목이다(위키피디아). 과거에 편출·상장폐지된
종목이 빠지므로 생존 편향이 있다 — 결과를 해석할 때 반드시 감안한다.

패널(index=거래일, columns=티커):
  open/high/low/close : 배당·분할 수정가 (비수정가 × Adj Close/Close)
  close_raw, volume   : 비수정 종가, 거래량 (거래대금 순위용: 스캐너와 같이 Close × Volume)
"""
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from io import StringIO

from common.config import paths

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NDX_URL = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
INDEX_TICKER = "^GSPC"


def _dir() -> Path:
    d = paths()["data_dir"] / "us"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_html(url: str) -> list:
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return pd.read_html(StringIO(r.text))


def _ticker_column(tables: list):
    """Stock-Scanner(scanner_us._find_ticker_column)와 같은 방식: 값이 티커 모양인 컬럼."""
    for t in sorted(tables, key=len, reverse=True):
        if len(t) < 50:
            continue
        for col in t.columns:
            vals = t[col].astype(str).str.strip()
            if vals.str.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?").mean() >= 0.9:
                return vals
    return None


def current_constituents() -> pd.DataFrame:
    """현재 S&P500·NASDAQ100 구성종목. 첫 호출 결과를 data/us/constituents.csv에 고정한다
    (재실행해도 같은 유니버스를 쓰도록)."""
    p = _dir() / "constituents.csv"
    if p.exists():
        return pd.read_csv(p)
    sp = _read_html(SP500_URL)[0]["Symbol"].astype(str).str.strip()
    ndx = _ticker_column(_read_html(NDX_URL))
    if ndx is None:
        raise RuntimeError("NASDAQ100 표에서 티커 컬럼을 찾지 못함")
    rows = ([{"ticker": t, "index": "SP500"} for t in sp]
            + [{"ticker": t, "index": "NDX"} for t in ndx])
    df = pd.DataFrame(rows)
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    df["fetched"] = date.today().isoformat()
    df.to_csv(p, index=False)
    return df


def download(tickers: list, start: str = "2005-01-01", name: str = "prices") -> pd.DataFrame:
    """일봉(long: date, ticker, Open, High, Low, Close, Adj Close, Volume). 캐시가 있으면 재사용,
    캐시에 없는 티커만 추가로 받는다."""
    import yfinance as yf

    p = _dir() / f"{name}.parquet"
    have = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    done = set(have["ticker"]) if len(have) else set()
    todo = [t for t in dict.fromkeys(tickers) if t not in done]
    frames = [have] if len(have) else []
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=start, auto_adjust=False, group_by="ticker",
                                  threads=True, progress=False)
                break
            except Exception:
                time.sleep(30 * (attempt + 1))
        else:
            raise RuntimeError(f"yfinance 다운로드 실패: {chunk[:3]}...")
        for t in chunk:
            try:
                g = raw[t] if len(chunk) > 1 else raw
            except KeyError:
                continue
            g = g.dropna(subset=["Close"])
            if g.empty:
                continue
            g = g.reset_index().rename(columns={"Date": "date"})
            g["ticker"] = t
            frames.append(g[["date", "ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"]])
        time.sleep(2)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df.to_parquet(p)
    return df


def panels(prices: pd.DataFrame) -> dict:
    """long → 패널. OHLC는 Adj Close/Close 비율로 수정한다."""
    wide = {c: prices.pivot_table(index="date", columns="ticker", values=c, aggfunc="last")
            for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume")}
    factor = wide["Adj Close"] / wide["Close"]
    return {
        "open": wide["Open"] * factor, "high": wide["High"] * factor,
        "low": wide["Low"] * factor, "close": wide["Adj Close"],
        "close_raw": wide["Close"], "volume": wide["Volume"],
    }
