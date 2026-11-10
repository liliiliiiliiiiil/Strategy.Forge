"""깡토 블로그 "돌파 VS 눌림" 재현 실행. 리포 루트에서:

  python -m studies.breakout_vs_pullback.run events   # 2단계: 해석별 이벤트 건수만 (여기서 멈추고 확인)
  python -m studies.breakout_vs_pullback.run          # 4·5단계: 매매·계좌 표 (블로그 수치와 나란히)
  python -m studies.breakout_vs_pullback.run sens     # 6단계: 해석을 바꿔도 결론이 유지되는지

출력: output/breakout_vs_pullback/{trades.csv, tables.md, sens.md}
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_yaml, paths
from studies.breakout_vs_pullback import sim

HERE = Path(__file__).resolve().parent


def cfg() -> dict:
    return load_yaml(HERE / "config.yaml")


def prepare(c: dict) -> dict:
    """실데이터 준비 (PC의 krx_data 필요). 테스트는 같은 모양의 dict를 합성해 build()에 넘긴다."""
    from common import krx, tfb
    from studies.rs_breakout.scanner import non_etf_codes

    pr = c["period"]
    P = krx.panels(start=pr["data_start"], end=pr["end"])
    codes = non_etf_codes(P["close"].columns, krx.names())
    P = {k: v[codes] for k, v in P.items()}
    dates = P["close"].index
    mk = krx.market_panel(dates, codes).ffill().bfill()    # 신규상장 구간은 상장 시장으로 채운다
    halted = P["halted"].fillna(False).astype(bool)
    idx = krx.index_close().reindex(dates)
    regime = idx > idx.rolling(c["rules"]["regime_ma"], min_periods=c["rules"]["regime_ma"]).mean()
    close_live = P["close"].where(~halted)
    return {"P": {k: P[k] for k in ("open", "high", "low", "close")}, "value": P["value"],
            "halted": halted, "market": mk, "regime": regime, "names": krx.names(),
            # 엔진의 이동평균: 그날까지 종가, 거래정지일 제외
            "ma": lru_cache(None)(lambda n: tfb.indicators().moving_average(close_live, n))}


def event_panel(D: dict, c: dict, dedup: int, value_window: int):
    """(이벤트 패널, 직전 평균 거래대금 패널)."""
    r, it = c["rules"], c["interp"]
    close = D["P"]["close"]
    avg_value = D["value"].shift(1).rolling(value_window, min_periods=value_window).mean()
    limit_up = (close / close.shift(1) - 1 >= it["limit_up_pct"]) & (close >= D["P"]["high"])
    ok = ((avg_value >= r["min_avg_value"]) & D["market"].isin(["KOSPI", "KOSDAQ"])
          & ~D["halted"] & ~limit_up)
    ev = sim.find_events(sim.new_high(close, it["high_lookback"]), ok, dedup)
    lo = close.index.searchsorted(pd.Timestamp(c["period"]["start"]))
    hi = len(close) - it["pullback_window"]      # 눌림 창이 데이터 끝에 걸리는 이벤트는 뺀다
    ev.iloc[:lo] = False
    ev.iloc[hi:] = False
    return ev, avg_value


def build(D: dict, c: dict, dedup=None, value_window=None, pullback_ref=None,
          pullback_ma=None, window=None) -> pd.DataFrame:
    """이벤트별 돌파·눌림 매매 표. 인자를 주면 그 해석만 기본값 대신 쓴다."""
    r, it = c["rules"], c["interp"]
    dedup = it["dedup_days"] if dedup is None else dedup
    ev, avg_value = event_panel(D, c, dedup, value_window or it["value_window"])
    ma_pull = D["ma"](pullback_ma or r["pullback_ma"])
    ref = ma_pull.ffill().shift(1) if (pullback_ref or it["pullback_ref"]) == "prev" else ma_pull
    t = sim.simulate_trades(D["P"], D["halted"], ev, D["ma"](r["exit_ma"]), ref,
                            r["stop_ratio"], window or it["pullback_window"])
    i = ev.index.get_indexer(t["event_date"])
    j = ev.columns.get_indexer(t["code"])
    t["avg_value"] = avg_value.to_numpy()[i, j]
    t["market"] = D["market"].to_numpy()[i, j]
    # 신고가 당일, 소속 시장 지수 종가가 200일선 위인가
    t["regime_up"] = D["regime"].to_numpy()[i, D["regime"].columns.get_indexer(t["market"])]
    t.insert(1, "name", t["code"].map(D["names"]))
    return t


# ── 통계 ────────────────────────────────────────────────────
def trade_rows(t: pd.DataFrame, c: dict) -> list:
    """[항목, 블로그, 재현] 행. 비용 차감 전."""
    tg = c["targets"]
    filled = t["pb_ret"].notna()
    bo, pb, pb0 = t["bo_ret"], t.loc[filled, "pb_ret"], t["pb_ret"].fillna(0.0)
    unf = t.loc[~filled, "bo_ret"]
    up = t["regime_up"].astype(bool)
    year = t["event_date"].dt.year
    yearly = pd.DataFrame({"bo": bo.groupby(year).mean(), "pb": pb0.groupby(year).mean()})
    week = t["event_date"].dt.to_period("W")
    weekly = bo.groupby(week).mean() > pb0.groupby(week).mean()
    top = int(len(bo) * c["extra"]["top_pct_exclude"])
    return [
        ["이벤트 수", tg["events"], len(t)],
        ["눌림 체결 수", tg["pullback_fills"], int(filled.sum())],
        ["눌림 미체결 비율", 1 - tg["pullback_fills"] / tg["events"], 1 - filled.mean()],
        ["돌파 평균", tg["bo_mean"], bo.mean()],
        ["눌림 평균 (체결 건)", tg["pb_mean"], pb.mean()],
        ["돌파 승률", tg["bo_win"], (bo > 0).mean()],
        ["눌림 승률 (체결 건)", tg["pb_win"], (pb > 0).mean()],
        ["돌파 손절 비율", tg["bo_stop_share"], (t["bo_reason"] == "stop").mean()],
        ["돌파 > 눌림인 해 / 전체 해 (미체결 0)", "전부",
         f"{int((yearly['bo'] > yearly['pb']).sum())} / {len(yearly)}"],
        ["돌파 > 눌림인 주 비율 (미체결 0)", "돌파 우위", weekly.mean()],
        ["미체결 종목의 돌파 평균", tg["unfilled_bo_mean"], unf.mean()],
        ["미체결 종목의 돌파 승률", tg["unfilled_bo_win"], (unf > 0).mean()],
        ["미체결 종목 비중: 돌파 순수익 합 기준", tg["unfilled_profit_share"], unf.sum() / bo.sum()],
        ["미체결 종목 비중: 돌파 이익 매매 합 기준", tg["unfilled_profit_share"],
         unf[unf > 0].sum() / bo[bo > 0].sum()],
        ["2배 이상 번 돌파 중 미체결 비중", tg["doubled_unfilled_share"], (~filled)[bo >= 1.0].mean()],
        ["눌림 체결 종목만: 돌파 평균", "눌림과 비슷", bo[filled].mean()],
        ["지수 200일선 위: 돌파 평균", tg["bo_mean_regime_up"], bo[up].mean()],
        ["지수 200일선 아래: 돌파 평균", "0 근처", bo[~up].mean()],
        ["지수 200일선 아래: 눌림 평균 (체결 건)", "음수", t.loc[filled & ~up, "pb_ret"].mean()],
        [f"(추가) 수익 상위 {c['extra']['top_pct_exclude']:.0%} 제외 돌파 평균", "-",
         bo.sort_values().iloc[:len(bo) - top].mean()],
        ["(추가) 돌파 중앙값", "-", bo.median()],
        ["(추가) 눌림 중앙값 (체결 건)", "-", pb.median()],
    ]


def pf_trades(t: pd.DataFrame, strat: str, regime_filter: bool) -> pd.DataFrame:
    x = t[t["regime_up"].astype(bool)] if regime_filter else t
    if strat == "bo":
        m = {"event_date": "entry_date", "bo_px": "entry_px", "bo_exit_date": "exit_date",
             "bo_exit_px": "exit_px"}
    else:
        x = x[x["pb_ret"].notna()]
        m = {"pb_entry_date": "entry_date", "pb_px": "entry_px", "pb_exit_date": "exit_date",
             "pb_exit_px": "exit_px"}
    return x.rename(columns=m)[["code", *m.values()]].assign(priority=x["avg_value"])


def pf_stats(t: pd.DataFrame, D: dict, c: dict, strat: str, regime_filter: bool, slots: int):
    """(누적수익률, 연복리, MDD)."""
    p = c["portfolio"]
    close = D["P"]["close"].loc[c["period"]["start"]:]
    curve = sim.portfolio(pf_trades(t, strat, regime_filter), close, slots, p["fee"],
                          sim.tax_fn(p["sell_tax"]))
    return curve.iloc[-1] - 1, sim.cagr(curve), sim.mdd(curve)


def portfolio_rows(t: pd.DataFrame, D: dict, c: dict) -> list:
    rows = []
    ex = c["extra"]["exclude_year"]
    for filt in (False, True):
        for slots in c["portfolio"]["slots"]:
            for strat in ("bo", "pb"):
                key = f"{'filter' if filt else 'nofilter'}_{strat}_{slots}"
                tgt = c["targets"]["portfolio"].get(key)
                got = pf_stats(t, D, c, strat, filt, slots)
                rows.append([key, _triple(tgt) if tgt else "-", _triple(got)])
                if filt:
                    col = "event_date" if strat == "bo" else "pb_entry_date"
                    got = pf_stats(t[t[col].dt.year != ex], D, c, strat, filt, slots)
                    rows.append([f"(추가) {key}, {ex}년 진입 제외", "-", _triple(got)])
    return rows


def case_rows(t: pd.DataFrame, c: dict) -> list:
    rows = []
    for cs in c["cases"]:
        x = t[(t["code"] == cs["code"]) & (t["event_date"].dt.strftime("%Y-%m") == cs["month"])]
        if x.empty:
            rows.append([cs["note"], "이벤트 없음", "", "", "", ""])
        for r in x.itertuples():
            rows.append([cs["note"], f"{r.event_date:%Y-%m-%d}", _fmt(r.bo_ret),
                         "미체결" if pd.isna(r.pb_ret) else f"{r.pb_entry_date:%Y-%m-%d}",
                         "" if pd.isna(r.pb_ret) else _fmt(r.pb_px / r.bo_px - 1), _fmt(r.pb_ret)])
    return rows


# ── 출력 ────────────────────────────────────────────────────
def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return "" if pd.isna(v) else f"{v:+.2%}"


def _triple(v) -> str:
    return " / ".join(f"{x:+.1%}" for x in v)


def _md(head: list, rows: list) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    out += ["| " + " | ".join(_fmt(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def out_dir() -> Path:
    d = paths()["output_dir"] / "breakout_vs_pullback"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_events(D, c):
    """해석별 이벤트 건수. 목표 건수의 ±20% 밖이면 여기서 멈추고 어느 해석을 쓸지 정한다."""
    cal, rows = c["calibration"], []
    for vw in cal["value_window"]:
        for dd in cal["dedup_days"]:
            ev, _ = event_panel(D, c, dd, vw)
            n = int(ev.to_numpy().sum())
            rows.append([f"거래대금 {vw}일 평균, 중복 제거 {dd}일", n, n / c["targets"]["events"] - 1])
    print(f"데이터: {D['P']['close'].index[0]:%Y-%m-%d} ~ {D['P']['close'].index[-1]:%Y-%m-%d}")
    print(_md(["해석", "이벤트 수", f"목표 {c['targets']['events']:,} 대비"], rows))


def cmd_run(D, c):
    r, it = c["rules"], c["interp"]
    t = build(D, c)
    t.to_csv(out_dir() / "trades.csv", index=False, encoding="utf-8-sig")
    parts = [f"데이터: {D['P']['close'].index[0]:%Y-%m-%d} ~ {D['P']['close'].index[-1]:%Y-%m-%d}",
             "## 매매 단위 (비용 전)", _md(["항목", "블로그", "재현"], trade_rows(t, c)),
             "## 개별 사례",
             _md(["사례", "신고가일", "돌파 수익", "눌림 매수일", "눌림가/돌파가", "눌림 수익"], case_rows(t, c)),
             "## 계좌 (비용 후) — 누적수익률 / 연복리 / MDD",
             _md(["설정", "블로그", "재현"], portfolio_rows(t, D, c))]
    # 변형: 15일선 눌림, 석 달 대기
    a = build(D, c, pullback_ma=r["pullback_ma_alt"])
    long = build(D, c, window=it["pullback_window_long"])
    rows = [[f"{r['pullback_ma_alt']}일선 눌림: 돌파 평균 / 눌림 평균(미체결 0)", "돌파 우위",
             f"{a['bo_ret'].mean():+.2%} / {a['pb_ret'].fillna(0).mean():+.2%}"]]
    for th in (0.5, 1.0):      # "크게 간 종목"의 기준을 블로그가 밝히지 않아 두 기준 모두 싣는다
        x = long[(long["bo_ret"] >= th) & long["pb_ret"].notna()]
        rows.append([f"{it['pullback_window_long']}일 대기: 돌파 +{th:.0%} 이상 종목 중 눌림가 > 돌파가",
                     "80% 이상", (x["pb_px"] > x["bo_px"]).mean()])
    parts += ["## 변형", _md(["항목", "블로그", "재현"], rows)]
    text = "\n\n".join(parts)
    (out_dir() / "tables.md").write_text(text, encoding="utf-8")
    print(text)


def cmd_sens(D, c):
    """해석 3번(중복 제거)·5번(눌림 체결 기준선)을 바꿔도 '돌파 > 눌림'이 유지되는가."""
    it = c["interp"]
    alts = [("기본", {})]
    alts += [(f"중복 제거 {d}일", {"dedup": d}) for d in c["calibration"]["dedup_days"]
             if d != it["dedup_days"]]
    alts += [("눌림 기준선: 당일 10일선", {"pullback_ref": "same"})]
    slots = c["portfolio"]["slots"][0]
    rows = []
    for label, kw in alts:
        t = build(D, c, **kw)
        rows.append([label, len(t), t["bo_ret"].mean(), t["pb_ret"].mean(), t["pb_ret"].fillna(0).mean(),
                     _triple(pf_stats(t, D, c, "bo", True, slots)),
                     _triple(pf_stats(t, D, c, "pb", True, slots))])
    text = _md(["해석", "이벤트", "돌파 평균", "눌림 평균(체결)", "눌림 평균(미체결 0)",
                f"계좌 돌파 (필터, {slots}칸)", f"계좌 눌림 (필터, {slots}칸)"], rows)
    (out_dir() / "sens.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    c = cfg()
    D = prepare(c)
    {"events": cmd_events, "run": cmd_run, "sens": cmd_sens}[sys.argv[1] if len(sys.argv) > 1 else "run"](D, c)


if __name__ == "__main__":
    main()
