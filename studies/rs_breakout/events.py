"""후보 목록 → 자동매수 체결 재현 → 이벤트별 변수·성과 기록.

체결 규칙 (사전 고정, config.yaml events.* / execution.*). 증권사 조건부 시장가 주문 기준:
  - 트리거 = 후보 등록일(D)의 52주 종가 고가
  - D+1 ~ D+order_valid_days 안에서 당일 고가 >= 트리거인 첫날 체결. 거래정지일(고가 NaN)은 체결 없음
  - 체결가 = max(시가, 트리거) × (1 + 돌파 매수 슬리피지)
  - 성과는 N거래일 뒤 종가 기준이고, 왕복 수수료·세금을 수익률에서 뺀다 (매도 슬리피지 없음)
  - 같은 날 여러 등록 건이 체결되면 가장 최근 등록 건을 쓴다
  - 직전 '이벤트' 체결 이후 dedup_days 거래일 안의 재체결은 새 이벤트로 세지 않는다

기록 변수는 모두 체결 전일(j-1)까지의 데이터로 계산한다. 예외는 체결일 정보 자체인
갭 여부·갭 크기·체결일 종가 위치이며, 보고서에 '사후 분류'로 표시한다.

출력: output/rs_breakout/events_{kr,us}.csv, output/rs_breakout/candidates_{kr,us}.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import krx, us
from common.config import load_yaml, paths
from common.rs import rs_percentile
from studies.rs_breakout import scanner as sc

HERE = Path(__file__).resolve().parent


def cfg() -> dict:
    return load_yaml(HERE / "config.yaml")


def out_dir() -> Path:
    d = paths()["output_dir"] / "rs_breakout"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── 공통 엔진 ───────────────────────────────────────────────
def unavailable(o, h, halted):
    """정지 표시를 우선하며 유효한 시가·고가가 없으면 체결 후보에서 제외한다."""
    return halted | ~np.isfinite(o) | (o <= 0) | ~np.isfinite(h) | (h <= 0)


def simulate(P: dict, cand: pd.DataFrame, trigger: pd.DataFrame, ratio: pd.DataFrame,
             rs: pd.DataFrame, rs_line: pd.DataFrame, regime_up: pd.DataFrame,
             ev: dict, start, halted=None) -> pd.DataFrame:
    """P: open/high/low/close 패널. rs_line: 종목별 RS 라인. regime_up: 종목별(소속 지수) 전일 기준
    200일선 위 여부. 모든 패널은 같은 index·columns."""
    dates = P["close"].index
    n_valid, dd = ev["order_valid_days"], ev["dedup_days"]
    H, X, F = ev["horizons"], ev["excursion_days"], ev["fail_days"]
    lead, rows_rsl = ev["rs_line_lead_days"], ev["rs_line_high_rows"]
    start_i = dates.searchsorted(pd.Timestamp(start))

    # RS 라인 52주 신고가: 그날 값이 최근 rows_rsl행(그날 포함) 최고치 이상. 행이 모자라면 판정 안 함
    rsl_high = rs_line.rolling(rows_rsl, min_periods=rows_rsl).max()
    rsl_new = (rs_line >= rsl_high) & rsl_high.notna()
    rsl_ok = rsl_high.notna()

    out = []
    cand = cand.loc[:, cand.iloc[start_i:].any()]
    for code in cand.columns:
        o, h, l, c = (P[k][code].to_numpy(float) for k in ("open", "high", "low", "close"))
        blocked = unavailable(o, h, halted[code].to_numpy(bool) if halted is not None else False)
        trg = trigger[code].to_numpy(float)
        reg_idx = np.flatnonzero(cand[code].to_numpy(bool))
        reg_idx = reg_idx[reg_idx >= start_i]
        fills = {}
        for i in reg_idx:
            lo, hi = i + 1, min(i + n_valid, len(dates) - 1)
            if lo > hi:
                continue
            window = slice(lo, hi + 1)
            hit = np.flatnonzero((h[window] >= trg[i]) & ~blocked[window])
            if hit.size == 0:
                continue
            j = lo + hit[0]
            fills[j] = i        # reg_idx가 오름차순이라 같은 j면 가장 최근 등록 건이 남는다
        last = -10 ** 9
        for j in sorted(fills):
            if j - last <= dd:
                continue
            last = j
            i = fills[j]
            T = trg[i]
            gap = o[j] > T
            px = max(o[j], T)          # 슬리피지 전 기준 체결가. 슬리피지·비용은 apply_costs에서
            rec = {"code": code, "reg_date": dates[i], "fill_date": dates[j], "trigger": T,
                   "fill_ref": px, "reg_ratio": ratio[code].iat[i],
                   "rs": rs[code].iat[j - 1], "gap": bool(gap),
                   "gap_pct": (o[j] / T - 1) if gap else 0.0,
                   "close_above_trigger": bool(c[j] >= T),
                   "regime_up": regime_up[code].iat[j - 1]}
            w0, w1 = max(j - lead, 0), j - 1
            win_new = rsl_new[code].iloc[w0:w1 + 1]
            rec["rsl_lead"] = bool(win_new.any()) if rsl_ok[code].iloc[w0:w1 + 1].any() else np.nan
            rec["rsl_lead_date"] = win_new.index[win_new.to_numpy(bool)][-1] if win_new.any() else pd.NaT
            for hz in H:
                k = j + hz
                rec[f"r{hz}_gross"] = c[k] / px - 1 if k < len(dates) and np.isfinite(c[k]) else np.nan
            k = j + X
            if k < len(dates) and np.isfinite(c[k]):
                rec["mfe_gross"] = np.nanmax(h[j + 1:k + 1]) / px - 1
                rec["mae_gross"] = np.nanmin(l[j + 1:k + 1]) / px - 1
            else:
                rec["mfe_gross"] = rec["mae_gross"] = np.nan
            k = j + F
            if k < len(dates) and np.isfinite(c[k]):
                rec["fail"] = bool(np.nanmin(c[j:k + 1]) <= T * (1 - ev["fail_pct"]))
            else:
                rec["fail"] = np.nan
            # 앞으로의 창이 모자란 사유: 데이터 끝 vs 상장폐지(종가 소멸)
            k = j + max(H)
            rec["truncated"] = ("" if k < len(dates) and np.isfinite(c[k])
                                else "data_end" if k >= len(dates) else "delisted")
            out.append(rec)
    if not out:
        # 전부 미체결인 기간에도 비용 계산과 CSV 헤더의 스키마를 보존한다.
        return pd.DataFrame(columns=[
            "code", "reg_date", "fill_date", "trigger", "fill_ref", "reg_ratio", "rs",
            "gap", "gap_pct", "close_above_trigger", "regime_up", "rsl_lead", "rsl_lead_date",
            *(f"r{hz}_gross" for hz in H), "mfe_gross", "mae_gross", "fail", "truncated",
        ])
    return pd.DataFrame(out).sort_values(["fill_date", "code"]).reset_index(drop=True)


def apply_costs(e: pd.DataFrame, slip: float, cost: float, horizons) -> pd.DataFrame:
    """슬리피지 전 수익률(*_gross, 기준 체결가 max(시가, 트리거) 대비)에서 실제 성과를 만든다.

    체결가 = 기준 × (1 + slip). r{h} = (1 + gross) / (1 + slip) - 1 - 왕복 비용.
    MFE/MAE는 가격 경로라 비용은 빼지 않고 체결가만 슬리피지로 옮긴다.
    돌파 실패(트리거 대비 종가)는 체결가와 무관해 바뀌지 않는다.
    """
    e = e.copy()
    e["fill_price"] = e["fill_ref"] * (1 + slip)
    for hz in horizons:
        e[f"r{hz}"] = (1 + e[f"r{hz}_gross"]) / (1 + slip) - 1 - cost
    for k in ("mfe", "mae"):
        e[k] = (1 + e[f"{k}_gross"]) / (1 + slip) - 1
    return e


def _regime(idx_close: pd.Series, n: int) -> pd.Series:
    """전일 기준 지수 > n일선. 체결일 j에서 j-1 값을 읽으므로 여기서는 당일 값으로 둔다."""
    ma = idx_close.rolling(n, min_periods=n).mean()
    return (idx_close > ma).where(ma.notna())


# ── 준비: 후보·트리거·RS·RS 라인·국면 (exit_rules 단계와 공유) ──────────
def prepare_kr(c: dict) -> dict:
    s, ev = c["scanner"], c["events"]
    P = krx.panels(end=ev["kr_end"])
    names = krx.names()
    codes = sc.non_etf_codes(P["close"].columns, names)
    P = {k: v[codes] for k, v in P.items()}
    dates = P["close"].index
    market = krx.market_panel(dates, codes)

    uni = sc.kr_universe_new(P, market, s)
    met = sc.kr_metrics(P["close"], s)
    cand = sc.candidates(uni, met, s)

    # RS: 그날 KOSPI·KOSDAQ 전 종목(ETF 제외) 대비 백분위 (252거래일 미만은 NaN)
    rs = rs_percentile(P["close"], market.isin(["KOSPI", "KOSDAQ"]))

    idx = krx.index_close().reindex(dates)
    # 종목의 소속 시장으로 RS 라인·국면에 쓸 지수를 고른다. 월말 스냅샷 전 신규상장 구간은
    # 상장 시장을 뒤에서 채운다(상장 시장은 상장일에 이미 알려진 정보라 미래참조가 아니다)
    mk = market.ffill().bfill()
    kospi = pd.DataFrame(np.repeat(idx["KOSPI"].to_numpy()[:, None], len(codes), 1), dates, codes)
    kosdaq = pd.DataFrame(np.repeat(idx["KOSDAQ"].to_numpy()[:, None], len(codes), 1), dates, codes)
    idx_panel = kospi.where(mk == "KOSPI", kosdaq)
    rs_line = P["close"] / idx_panel
    reg = {m: _regime(idx[m], ev["regime_ma"]) for m in ("KOSPI", "KOSDAQ")}
    regime_up = pd.DataFrame(np.repeat(reg["KOSPI"].to_numpy()[:, None], len(codes), 1), dates, codes)
    regime_up = regime_up.where(mk == "KOSPI",
                                pd.DataFrame(np.repeat(reg["KOSDAQ"].to_numpy()[:, None], len(codes), 1),
                                             dates, codes))
    halted = P["halted"].fillna(False).astype(bool)   # 상장 전·폐지 후 결측은 False (가격 NaN으로 따로 걸러짐)
    return {"P": {k: P[k] for k in ("open", "high", "low", "close")}, "halted": halted,
            "cand": cand, "trigger": met["high"], "ratio": met["ratio"], "rs": rs, "rs_line": rs_line,
            "regime_up": regime_up, "uni": uni, "start": ev["kr_start"],
            "name_of": lambda codes_: codes_.map(names),
            "market_of": lambda d, k: mk.at[d, k]}


def prepare_us(c: dict) -> dict:
    s, ev = c["scanner"], c["events"]
    cons = us.current_constituents()
    tick = sorted(set(cons["ticker"]))
    prices = us.download(tick + [us.INDEX_TICKER], start=ev["us_download_start"])
    prices = prices[prices["date"] <= pd.Timestamp(ev["us_end"])]
    U = us.panels(prices)
    dates = U["close"][us.INDEX_TICKER].dropna().index
    U = {k: v.reindex(dates) for k, v in U.items()}
    spx = U["close"][us.INDEX_TICKER]
    tick = [t for t in tick if t in U["close"].columns]
    P = {k: U[k][tick] for k in ("open", "high", "low", "close")}

    uni = sc.us_universe(U["close_raw"], U["volume"], tick, s)
    met = sc.us_metrics(P["close"], s)
    cand = sc.candidates(uni.reindex(columns=tick), met, s)

    rs = rs_percentile(P["close"], P["close"].notna())      # 그날 유니버스 대비
    rs_line = P["close"].div(spx, axis=0)
    reg = _regime(spx, ev["regime_ma"])
    regime_up = pd.DataFrame(np.repeat(reg.to_numpy()[:, None], len(tick), 1), dates, tick)
    # 미장은 거래정지 표시가 없다. 가격이 없는 날(상장 전·후)을 정지일처럼 건너뛴다
    halted = P["high"].isna() & P["close"].notna()
    return {"P": P, "halted": halted, "cand": cand, "trigger": met["high"], "ratio": met["ratio"],
            "rs": rs, "rs_line": rs_line, "regime_up": regime_up, "uni": uni, "start": ev["us_start"],
            "name_of": lambda codes_: codes_, "market_of": lambda d, k: "US"}


def _build(D: dict, ev: dict):
    events = simulate(D["P"], D["cand"], D["trigger"], D["ratio"], D["rs"], D["rs_line"],
                      D["regime_up"], ev, D["start"], halted=D["halted"])
    events.insert(1, "name", D["name_of"](events["code"]))
    events.insert(2, "market", [D["market_of"](d, k) for d, k in zip(events["fill_date"], events["code"])])
    events.insert(3, "tv_rank", [D["uni"].at[d, k] for d, k in zip(events["reg_date"], events["code"])])
    n_cand = int(D["cand"].loc[D["start"]:].sum().sum())
    return events, n_cand


def build_kr(c: dict):
    return _build(prepare_kr(c), c["events"])


def build_us(c: dict):
    return _build(prepare_us(c), c["events"])


def main():
    c = cfg()
    od = out_dir()
    for label, fn in (("kr", build_kr), ("us", build_us)):
        events, n_cand = fn(c)
        x = c["execution"][label]
        events = apply_costs(events, x["breakout_slippage"], x["roundtrip_cost"], c["events"]["horizons"])
        events.to_csv(od / f"events_{label}.csv", index=False, encoding="utf-8-sig")
        if events.empty:
            print(f"{label}: 후보 등록 {n_cand:,}건 → 이벤트 0건")
            continue
        print(f"{label}: 후보 등록 {n_cand:,}건 → 이벤트 {len(events):,}건 "
              f"({events['fill_date'].min():%Y-%m-%d} ~ {events['fill_date'].max():%Y-%m-%d}), "
              f"RS 결측 {events['rs'].isna().sum()}건, 창 부족 {events['truncated'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
