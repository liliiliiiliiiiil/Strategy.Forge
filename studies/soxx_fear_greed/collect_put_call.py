"""SOXX 옵션 체인 전체 만기의 풋/콜 거래량 합계를 하루 한 줄씩 누적한다.

yfinance 옵션 체인은 현재 스냅샷만 주므로 과거 데이터가 없다 → 장 마감 후 매일 실행해 쌓는다.
GitHub Actions(.github/workflows/soxx_fear_greed.yml)에서 돌리므로 common.config(config.yaml)에 의존하지 않는다.

출력: studies/soxx_fear_greed/live/put_call.csv
  date, put_volume, call_volume, put_call_ratio, n_expiries
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

TICKER = "SOXX"
OUT = Path(__file__).parent / "live" / "put_call.csv"
COLUMNS = ["date", "put_volume", "call_volume", "put_call_ratio", "n_expiries"]


def fetch() -> dict | None:
    """오늘(뉴욕 기준)의 풋/콜 거래량 합. 휴장일(최신 일봉이 오늘이 아님)이면 None."""
    today = datetime.now(ZoneInfo("America/New_York")).date()
    tk = yf.Ticker(TICKER)
    last_bar = tk.history(period="5d", auto_adjust=True).index[-1].date()
    if last_bar != today:
        print(f"휴장일로 판단: 최신 일봉 {last_bar}, 오늘 {today}")
        return None

    puts = calls = 0
    expiries = tk.options
    for exp in expiries:
        chain = tk.option_chain(exp)
        puts += int(chain.puts["volume"].fillna(0).sum())
        calls += int(chain.calls["volume"].fillna(0).sum())
    return {
        "date": today.isoformat(),
        "put_volume": puts,
        "call_volume": calls,
        "put_call_ratio": round(puts / calls, 4) if calls else None,
        "n_expiries": len(expiries),
    }


def append(row: dict, path: Path = OUT) -> bool:
    """같은 날짜 행이 없을 때만 추가. 추가했으면 True."""
    if path.exists():
        if row["date"] in set(pd.read_csv(path, usecols=["date"])["date"].astype(str)):
            print(f"{row['date']} 행이 이미 있음, 건너뜀")
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
    return True


if __name__ == "__main__":
    row = fetch()
    if row is not None and append(row):
        print(f"추가: {row}")
