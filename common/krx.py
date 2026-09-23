"""국장 데이터: 백테스트 엔진의 krx_data/를 그대로 읽어 패널로 만든다 (복사하지 않음).

수정주가는 엔진의 `local_krx.adjusted()`(chg_pct 누적 복원)를 종목별로 호출해 만든다.
결과 패널은 data/krx/에 캐시한다 (원본이 바뀌지 않는 한 재사용).

패널: index=거래일, columns=종목코드
  open/high/low/close : 수정주가. 거래정지일의 시가·고가·저가는 NaN (엔진 규칙)
  value, mcap         : 비수정 거래대금·시가총액 (분할과 무관)
  volume_raw          : 비수정 거래량 (당일 종목 간 거래량 순위용)
  halted              : 거래정지일 여부

주의: 수정 배수는 마지막 날 실제 가격에 고정해 역산하므로 가격 '수준'은 최종일 기준이다.
두 시점의 가격 '비율'은 그 사이의 chg_pct만으로 정해져 미래 정보가 섞이지 않는다.
이 연구는 가격을 비율(고점 대비, 수익률)로만 쓴다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import tfb
from common.config import paths

PRICE_COLS = ("open", "high", "low", "close")
PANEL_COLS = PRICE_COLS + ("value", "mcap", "volume_raw", "halted")


def _cache_dir() -> Path:
    d = paths()["data_dir"] / "krx"
    d.mkdir(parents=True, exist_ok=True)
    return d


def krx_dir() -> Path:
    return paths()["krx_data"]


def panels(start: str = "2006-01-01", end: str = "2100-01-01", refresh: bool = False) -> dict:
    """전 종목 패널 dict. 첫 호출 때 한 번 만들어 캐시한다."""
    cdir = _cache_dir()
    files = {c: cdir / f"{c}.parquet" for c in PANEL_COLS}
    if not refresh and all(f.exists() for f in files.values()):
        out = {c: pd.read_parquet(f) for c, f in files.items()}
    else:
        lk = tfb.local_krx()
        raw = lk.daily(start, end, krx_dir=krx_dir())
        cols = {c: {} for c in PANEL_COLS}
        for code, adj in lk.adjusted_by_ticker(raw):
            adj["volume_raw"] = adj["volume"] * adj["adj_factor"]
            for c in PANEL_COLS:
                cols[c][code] = adj[c]
        out = {}
        for c in PANEL_COLS:
            p = pd.DataFrame(cols[c]).sort_index()
            p.columns = p.columns.astype(str)
            p.index.name = "date"
            if c in PRICE_COLS:
                p = p.astype("float64")
            p.to_parquet(files[c])
            out[c] = p
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    return {c: p.loc[(p.index >= s) & (p.index <= e)] for c, p in out.items()}


def market_panel(dates: pd.DatetimeIndex, codes) -> pd.DataFrame:
    """날짜별 종목의 시장(KOSPI/KOSDAQ/NaN). 월별 스냅샷 중 그날 이전 가장 최근 것을 쓴다
    (엔진 listing_info와 같은 규칙). 스냅샷에 없는 종목(KONEX 등)은 NaN."""
    mm = pd.read_parquet(krx_dir() / "market_map.parquet")
    mm["ticker"] = mm["ticker"].astype(str)
    snaps = np.sort(mm["date"].unique())
    wide = (mm.drop_duplicates(["date", "ticker"])
              .pivot(index="date", columns="ticker", values="market")
              .reindex(columns=list(codes)))
    pos = np.searchsorted(snaps, dates.values, side="right") - 1
    rows = wide.reindex(snaps).to_numpy(dtype=object)
    out = np.full((len(dates), len(wide.columns)), None, dtype=object)
    ok = pos >= 0
    out[ok] = rows[pos[ok]]
    return pd.DataFrame(out, index=dates, columns=wide.columns)


def names() -> pd.Series:
    """종목코드 → 현재 종목명 (과거 사명과 다를 수 있음)."""
    nm = pd.read_parquet(krx_dir() / "names.parquet")
    nm["ticker"] = nm["ticker"].astype(str)
    return nm.drop_duplicates("ticker").set_index("ticker")["name"]


def index_close() -> pd.DataFrame:
    """KOSPI·KOSDAQ 지수 종가 (columns = KOSPI, KOSDAQ)."""
    return tfb.local_krx().index_close(krx_dir())
