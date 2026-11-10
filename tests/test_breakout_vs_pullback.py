"""breakout_vs_pullback 시뮬레이션 규칙 검사. 합성 데이터만 써서 실데이터 없이 돈다.

실행: python -m pytest tests/test_breakout_vs_pullback.py -q
"""
import copy

import numpy as np
import pandas as pd
import pytest

from studies.breakout_vs_pullback import run as R
from studies.breakout_vs_pullback import sim

A = lambda *x: np.array(x, dtype=float)   # noqa: E731
NO_HALT = np.zeros(10, dtype=bool)
NAN = np.nan


# ── 이벤트 ───────────────────────────────────────────────────
def test_new_high_and_dedup():
    close = pd.DataFrame({"x": [1, 2, 3, 4, 5, 3, 3, 3, 6.0]})
    nh = sim.new_high(close, 3)
    assert list(np.flatnonzero(nh["x"])) == [3, 4, 8]          # 이력 3일이 찬 뒤부터 판정
    ok = pd.DataFrame(True, index=close.index, columns=close.columns)
    assert list(np.flatnonzero(sim.find_events(nh, ok, 0)["x"])) == [3, 4, 8]
    assert list(np.flatnonzero(sim.find_events(nh, ok, 2)["x"])) == [3, 8]   # 4는 직전 2일 안에 신고가
    assert list(np.flatnonzero(sim.find_events(nh, ok, 5)["x"])) == [3]      # 8도 직전 5일 안에 신고가
    ok.iloc[3] = False     # 첫 돌파를 못 사면(상한가 등) 뒤따르는 신고가로 대신하지 않는다
    assert list(np.flatnonzero(sim.find_events(nh, ok, 2)["x"])) == [8]


# ── 매도 ────────────────────────────────────────────────────
def _exit(o, l, c, ma, halted=NO_HALT, intraday=False):
    return sim.run_exit(0, 100.0, o, l, c, ma, halted, len(c) - 1, 0.92, intraday)


def test_stop_intraday_at_stop_price():
    r = _exit(o=A(100, 99, 96), l=A(99, 95, 91), c=A(100, 98, 93), ma=A(NAN, NAN, NAN))
    assert r == (2, 92.0, "stop")


def test_stop_gap_down_fills_at_open():
    r = _exit(o=A(100, 90), l=A(99, 88), c=A(100, 89), ma=A(NAN, NAN))
    assert r == (1, 90.0, "stop")


def test_trend_exit_next_open():
    # 1일째 종가 97 < 20일선 98 → 2일째 시가 96.5에 매도. 손절가(92)는 닿지 않음
    r = _exit(o=A(100, 99, 96.5), l=A(99, 96, 95), c=A(100, 97, 96), ma=A(90, 98, 98))
    assert r == (2, 96.5, "trend")


def test_trend_exit_skips_halted_day():
    halted = np.array([False, False, True, False])
    r = _exit(o=A(100, 99, NAN, 95), l=A(99, 96, NAN, 94), c=A(100, 97, 97, 94),
              ma=A(90, 98, 98, 98), halted=halted)
    assert r == (3, 95.0, "trend")


def test_no_exit_ends_at_last_close():
    r = _exit(o=A(100, 101, 102), l=A(99, 100, 101), c=A(100, 101, 103), ma=A(90, 91, 92))
    assert r == (2, 103.0, "end")


def test_entry_day_stop_only_for_intraday_entry():
    o, l, c, ma = A(100, 95), A(90, 94), A(95, 95), A(NAN, NAN)
    assert _exit(o, l, c, ma, intraday=True) == (0, 92.0, "stop")   # 눌림: 체결 뒤 같은 날 손절
    assert _exit(o, l, c, ma, intraday=False)[0] == 1               # 돌파: 종가 매수라 당일 저가 무관


# ── 눌림 매수 ─────────────────────────────────────────────────
def test_pullback_fills_at_reference_line():
    r = sim.pullback_entry(0, o=A(110, 106, 103), l=A(109, 105, 99), ref=A(NAN, 100, 100),
                           halted=NO_HALT, window=3, last=2)
    assert r == (2, 100.0)


def test_pullback_gap_down_fills_at_open():
    r = sim.pullback_entry(0, o=A(110, 98), l=A(109, 97), ref=A(NAN, 100), halted=NO_HALT, window=3, last=1)
    assert r == (1, 98.0)


def test_pullback_unfilled_outside_window_or_on_halt():
    o, l, ref = A(110, 106, 106, 106, 99), A(109, 105, 105, 105, 98), A(NAN, 100, 100, 100, 100)
    assert sim.pullback_entry(0, o, l, ref, NO_HALT, window=3, last=4) is None     # 4일째는 창 밖
    assert sim.pullback_entry(0, o, l, ref, NO_HALT, window=4, last=4) == (4, 99.0)
    halted = np.array([False, False, False, False, True])
    assert sim.pullback_entry(0, o, l, ref, halted, window=4, last=4) is None


# ── 계좌 ────────────────────────────────────────────────────
DATES = pd.bdate_range("2020-01-01", periods=4)


def _trades(rows):
    return pd.DataFrame(rows, columns=["code", "entry_date", "entry_px", "exit_date", "exit_px", "priority"])


def test_portfolio_slot_limit_and_priority():
    close = pd.DataFrame({"a": [10, 10, 10, 10.0], "b": [10, 10, 20, 20.0], "c": [10, 10, 30, 30.0]},
                         index=DATES)
    t = _trades([["a", DATES[0], 10, DATES[3], 10, 1], ["b", DATES[0], 10, DATES[3], 20, 3],
                 ["c", DATES[0], 10, DATES[3], 30, 2]])
    curve = sim.portfolio(t, close, 2, 0.0, lambda d: 0.0)
    # 우선순위 큰 b·c만 담긴다: 0.5 × 2 + 0.5 × 3 = 2.5
    assert curve.iloc[-1] == pytest.approx(2.5)
    assert curve.iloc[2] == pytest.approx(2.5)        # 보유 중에는 종가로 평가


def test_portfolio_costs_and_tax_table():
    close = pd.DataFrame({"a": [100, 105, 110.0, 110]}, index=DATES)
    t = _trades([["a", DATES[0], 100, DATES[2], 110, 1]])
    tax = sim.tax_fn([["2000-01-01", 0.003], [DATES[2].strftime("%Y-%m-%d"), 0.002]])
    assert tax(DATES[1]) == 0.003 and tax(DATES[2]) == 0.002
    curve = sim.portfolio(t, close, 1, 0.001, tax)
    assert curve.iloc[-1] == pytest.approx(1 / (100 * 1.001) * 110 * (1 - 0.001 - 0.002))


def test_portfolio_same_code_not_rebought_and_slot_reused_same_day():
    close = pd.DataFrame({"a": [10.0, 10, 10, 10], "b": [10.0, 10, 10, 10]}, index=DATES)
    t = _trades([["a", DATES[0], 10, DATES[3], 20, 1],
                 ["a", DATES[1], 10, DATES[3], 40, 1],    # 보유 중 → 건너뜀
                 ["b", DATES[0], 10, DATES[1], 10, 0],
                 ["b", DATES[1], 10, DATES[1], 5, 0]])    # b를 판 날 그 칸에 다시 사서 당일 손절
    curve = sim.portfolio(t, close, 2, 0.0, lambda d: 0.0)
    assert curve.iloc[-1] == pytest.approx(0.5 * 2 + 0.5 * 0.5)


# ── 전체 흐름: 합성 패널에서 미래참조·불변식 검사 ────────────────────
def _synthetic(n_days=700, n_codes=30, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    codes = [f"{i:06d}" for i in range(n_codes)]
    close = 1000 * np.exp(np.cumsum(rng.normal(0.001, 0.03, (n_days, n_codes)), axis=0))
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.01, close.shape))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, close.shape))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, close.shape))
    halted = rng.random(close.shape) < 0.01
    open_[halted] = high[halted] = low[halted] = np.nan
    for arr in (open_, high, low, close):
        arr[400:, 0] = np.nan                          # 0번 종목은 400일째에 상장폐지
    df = lambda a: pd.DataFrame(a, index=dates, columns=codes)   # noqa: E731
    P = {"open": df(open_), "high": df(high), "low": df(low), "close": df(close)}
    live = P["close"].where(~halted)
    return {"P": P, "value": df(np.full(close.shape, 2e9)), "halted": df(halted),
            "market": df(np.where(np.arange(n_codes) % 2, "KOSPI", "KOSDAQ")[None, :].repeat(n_days, 0)),
            "regime": pd.DataFrame(rng.random((n_days, 2)) < 0.6, index=dates, columns=["KOSPI", "KOSDAQ"]),
            "names": pd.Series(codes, index=codes),
            "ma": lambda n: live.rolling(n, min_periods=n).mean()}


def _cut(D, n):
    out = {k: (v.iloc[:n] if isinstance(v, pd.DataFrame) else v) for k, v in D.items()}
    out["P"] = {k: v.iloc[:n] for k, v in D["P"].items()}
    live = out["P"]["close"].where(~out["halted"])
    out["ma"] = lambda m: live.rolling(m, min_periods=m).mean()
    return out


@pytest.fixture(scope="module")
def cfg():
    c = copy.deepcopy(R.cfg())
    c["period"]["start"] = "2015-01-01"
    c["interp"]["high_lookback"] = 60
    return c


@pytest.fixture(scope="module")
def data():
    return _synthetic()


def test_trade_invariants(cfg, data):
    t = R.build(data, cfg)
    assert len(t) > 100 and t["pb_ret"].notna().sum() > 50 and t["pb_ret"].isna().sum() > 0
    assert (t["bo_exit_date"] > t["event_date"]).all()
    f = t[t["pb_ret"].notna()]
    assert (f["pb_entry_date"] > f["event_date"]).all() and (f["pb_exit_date"] >= f["pb_entry_date"]).all()
    # 손절 매도가는 손절가 이하, 그 밖의 손실은 장중 -8%를 넘지 않았던 매매다
    assert (t.loc[t["bo_reason"] == "stop", "bo_ret"] <= -0.08 + 1e-12).all()
    assert (f.loc[f["pb_reason"] == "stop", "pb_ret"] <= -0.08 + 1e-12).all()
    assert set(t["bo_reason"]) <= {"stop", "trend", "data_end", "delisted"}
    assert (t.loc[t["code"] == "000000", "bo_exit_date"] <= data["P"]["close"].index[399]).all()


def test_no_lookahead(cfg, data):
    """데이터를 500일째에서 잘라도, 그 전에 끝난 매매는 전체 데이터로 돌린 것과 같아야 한다."""
    n = 500
    dates = data["P"]["close"].index
    full, cut = R.build(data, cfg), R.build(_cut(data, n), cfg)
    full = full[full["event_date"] < dates[n - cfg["interp"]["pullback_window"]]].reset_index(drop=True)
    assert len(full) == len(cut) > 50
    done = full["bo_exit_date"] < dates[n - 1]
    cols = ["code", "event_date", "bo_exit_date", "bo_reason", "bo_ret", "regime_up"]
    pd.testing.assert_frame_equal(full.loc[done, cols], cut.loc[done, cols])
    done = full["pb_ret"].isna() | (full["pb_exit_date"] < dates[n - 1])
    cols = ["pb_entry_date", "pb_px", "pb_exit_date", "pb_reason", "pb_ret"]
    pd.testing.assert_frame_equal(full.loc[done, cols], cut.loc[done, cols])


def test_tables_and_portfolio_run(cfg, data):
    t = R.build(data, cfg)
    assert len(R.trade_rows(t, cfg)) > 10
    for strat in ("bo", "pb"):
        total, cagr, mdd = R.pf_stats(t, data, cfg, strat, True, 10)
        assert np.isfinite([total, cagr, mdd]).all() and -1 < mdd <= 0
    assert "| 항목 |" in R._md(["항목", "블로그", "재현"], R.trade_rows(t, cfg))
    assert len(R.case_rows(t, cfg)) == len(cfg["cases"])     # 합성 데이터엔 해당 종목이 없어 '이벤트 없음'
