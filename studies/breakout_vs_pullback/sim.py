"""돌파·눌림 시뮬레이션의 순수 함수. 데이터 소스와 무관해 합성 데이터로 테스트한다.

규칙 (config.yaml rules.* / interp.*, 근거는 docs/criteria.md):
  이벤트   : 종가가 직전 252거래일 최고 종가를 넘은 날. 직전 dedup거래일 안에 신고가가 없던 첫 돌파만 센다
  돌파 매수: 이벤트 당일 종가
  눌림 매수: 이벤트 다음 날부터 window거래일 안에 저가 <= 기준선인 첫날. 체결가 = min(시가, 기준선)
  매도 공통: 손절가 = 매수가 × stop_ratio. 저가 <= 손절가면 min(시가, 손절가)에 매도.
             종가 < 20일선이면 다음 거래일 시가에 매도. 가격이 더 없으면 마지막 종가
  하루 순서: ① 예약된 시가 매도 ② 장중 손절 ③ 종가 추세 판정(다음 날 시가 매도 예약)
  매수 당일: 돌파는 종가 매수라 손절 판정이 없다. 눌림은 장중 체결이라 체결 뒤 저가 <= 손절가면
             손절가에 매도한다 (기준선 → 손절가 순으로 내려가므로 순서 모호함이 없다)
  거래정지일(시가·고가 없음)은 모든 판정에서 건너뛴다.
"""
import numpy as np
import pandas as pd


def new_high(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """종가가 직전 lookback거래일(당일 제외) 최고 종가를 넘은 날. 이력이 모자라면 False."""
    return close > close.shift(1).rolling(lookback, min_periods=lookback).max()


def find_events(nh: pd.DataFrame, eligible: pd.DataFrame, dedup: int) -> pd.DataFrame:
    """신고가 중 이벤트로 셀 날. dedup > 0이면 직전 dedup거래일 안에 신고가가 없던 날만 남긴다.
    중복 제거는 가격만으로 먼저 하고, 그다음에 매수 가능 조건(eligible)을 건다."""
    nh = nh.astype(bool)
    if dedup > 0:
        recent = nh.shift(1, fill_value=False).astype(float).rolling(dedup, min_periods=1).max() > 0
        nh = nh & ~recent
    return nh & eligible


def run_exit(e, px, o, l, c, ma, halted, last, stop_ratio, intraday_entry):
    """e일에 px로 산 포지션의 매도. 반환: (매도일 인덱스, 매도가, 사유 stop/trend/end)."""
    stop = px * stop_ratio
    pending = False
    for k in range(e, last + 1):
        if halted[k]:
            continue
        if k > e:
            if pending:
                return k, o[k], "trend"
            if l[k] <= stop:
                return k, min(o[k], stop), "stop"
        elif intraday_entry and l[k] <= stop:
            return k, stop, "stop"
        if np.isfinite(ma[k]) and c[k] < ma[k]:
            pending = True
    return last, c[last], "end"


def pullback_entry(e, o, l, ref, halted, window, last):
    """이벤트 e 다음 날부터 window거래일 안에 저가 <= 기준선(ref)인 첫날.
    반환: (매수일 인덱스, 체결가) 또는 None. 시가가 기준선보다 낮으면 시가에 체결된다."""
    for k in range(e + 1, min(e + window, last) + 1):
        if halted[k] or not np.isfinite(ref[k]):
            continue
        if l[k] <= ref[k]:
            return k, min(o[k], ref[k])
    return None


def simulate_trades(P: dict, halted: pd.DataFrame, events: pd.DataFrame, ma_exit: pd.DataFrame,
                    pull_ref: pd.DataFrame, stop_ratio: float, window: int) -> pd.DataFrame:
    """이벤트마다 돌파 매매와 눌림 매매를 각각 만든다 (이벤트끼리는 독립, 계좌 제약 없음).
    P: open/high/low/close 패널. pull_ref: 그날 눌림 지정가로 쓸 기준선 값.
    눌림 미체결이면 pb_* 는 NaT/NaN."""
    dates = P["close"].index
    n = len(dates)
    rows = []
    for code in events.columns[events.any().to_numpy()]:
        o, h, l, c = (P[k][code].to_numpy(float) for k in ("open", "high", "low", "close"))
        hl = halted[code].to_numpy(bool) | ~np.isfinite(o) | ~np.isfinite(h)
        last = np.flatnonzero(np.isfinite(c))[-1]
        mx, ref = ma_exit[code].to_numpy(float), pull_ref[code].to_numpy(float)
        end_reason = "data_end" if last == n - 1 else "delisted"
        for e in np.flatnonzero(events[code].to_numpy(bool)):
            k, xpx, why = run_exit(e, c[e], o, l, c, mx, hl, last, stop_ratio, False)
            rec = {"code": code, "event_date": dates[e], "bo_px": c[e], "bo_exit_date": dates[k],
                   "bo_exit_px": xpx, "bo_reason": end_reason if why == "end" else why,
                   "bo_ret": xpx / c[e] - 1,
                   "pb_entry_date": pd.NaT, "pb_px": np.nan, "pb_exit_date": pd.NaT,
                   "pb_exit_px": np.nan, "pb_reason": "", "pb_ret": np.nan}
            ent = pullback_entry(e, o, l, ref, hl, window, last)
            if ent:
                j, px = ent
                k, xpx, why = run_exit(j, px, o, l, c, mx, hl, last, stop_ratio, True)
                rec.update(pb_entry_date=dates[j], pb_px=px, pb_exit_date=dates[k], pb_exit_px=xpx,
                           pb_reason=end_reason if why == "end" else why, pb_ret=xpx / px - 1)
            rows.append(rec)
    return pd.DataFrame(rows).sort_values(["event_date", "code"]).reset_index(drop=True)


def tax_fn(table):
    """[[적용 시작일, 세율], ...] → 매도일의 세율을 돌려주는 함수."""
    starts = pd.DatetimeIndex([pd.Timestamp(d) for d, _ in table])
    rates = [r for _, r in table]
    return lambda d: rates[starts.searchsorted(d, side="right") - 1]


def portfolio(trades: pd.DataFrame, close: pd.DataFrame, n_slots: int, fee: float, tax) -> pd.Series:
    """자산을 n_slots칸으로 나눠 매매를 골라 담는다. 반환: 일별 종가 평가 자산 (시작 1.0).

    trades: code, entry_date, entry_px, exit_date, exit_px, priority (큰 값부터 담는다).
    - 칸 크기 = 전일 종가 평가 자산 / n_slots (현금이 모자라면 남은 현금만큼)
    - 하루 순서: 기존 보유분 매도 → 매수 → 당일 산 것의 당일 손절
      (그날 비운 칸은 그날 다시 쓸 수 있다)
    - 이미 보유 중인 종목은 다시 사지 않는다. 칸이 없어 못 산 매매는 버린다
    - 매수: 수수료. 매도: 수수료 + 거래세(tax(매도일))
    """
    dates, col = close.index, {c: i for i, c in enumerate(close.columns)}
    px = close.ffill().to_numpy(float)
    by_entry = {d: g.sort_values("priority", ascending=False) for d, g in trades.groupby("entry_date")}
    cash, equity, held, curve = 1.0, 1.0, {}, []
    for i, d in enumerate(dates):
        for after_buy in (False, True):
            if after_buy:
                g = by_entry.get(d)
                for t in (g.itertuples() if g is not None else ()):
                    if len(held) >= n_slots or cash <= 0:
                        break
                    if t.code in held:
                        continue
                    alloc = min(equity / n_slots, cash)
                    held[t.code] = (alloc / (t.entry_px * (1 + fee)), t.exit_date, t.exit_px, d)
                    cash -= alloc
            for code in [k for k, v in held.items() if v[1] == d and (v[3] == d) == after_buy]:
                sh, _, xpx, _ = held.pop(code)
                cash += sh * xpx * (1 - fee - tax(d))
        equity = cash + sum(v[0] * px[i, col[k]] for k, v in held.items())
        curve.append(equity)
    return pd.Series(curve, index=dates)


def cagr(curve: pd.Series) -> float:
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    return curve.iloc[-1] ** (1 / years) - 1


def mdd(curve: pd.Series) -> float:
    return (curve / curve.cummax() - 1).min()
