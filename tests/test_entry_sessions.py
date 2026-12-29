"""로컬 시세·엔진 없이 두 연구 경로의 첫 유효 체결일을 비교한다."""
import numpy as np
import pandas as pd
import pytest

from studies.rs_breakout import events, exit_rules


def data():
    dates = pd.bdate_range("2025-01-02", periods=8)

    def frame(value):
        return pd.DataFrame({"ABC": value}, index=dates)

    return dict(P=dict(open=frame(98.), high=frame(101.), low=frame(97.), close=frame(100.)),
                halted=frame(False), start=dates[0], cand=frame([True] + [False] * 7),
                trigger=frame(100.), ratio=frame(.98), rs=frame(85.), rs_line=frame(1.),
                regime_up=frame(True), uni=frame(1), name_of=lambda s: s,
                market_of=lambda d, k: "US")


@pytest.mark.parametrize("invalid", ["halted", "open", "high", "zero_open", "none"])
def test_first_valid_breakout(invalid):
    d, cfg = data(), events.cfg()
    if invalid == "halted":
        d["halted"].iat[1, 0] = True
    elif invalid == "zero_open":
        d["P"]["open"].iat[1, 0] = 0.
    elif invalid != "none":
        d["P"][invalid].iat[1, 0] = np.nan
    expected = d["cand"].index[1 if invalid == "none" else 2]
    fills, count = events._build(d, cfg["events"])
    assert count == 1
    assert fills.fill_date.tolist() == [expected]
    assert fills.fill_ref.tolist() == [100.]
    for mode in ("A", "B", "C"):
        trades = exit_rules.simulate(d, mode, cfg["execution"]["us"],
                                     cfg["exit_rules"], d["P"]["close"])
        assert trades.entry_date.tolist() == [expected + pd.offsets.BDay(int(mode == "C"))]


def test_expiry_does_not_extend_on_halt():
    d, ev = data(), dict(events.cfg()["events"], order_valid_days=1)
    d["halted"].iat[1, 0] = True
    fills, count = events._build(d, ev)
    assert count == 1 and fills.empty
    assert events.apply_costs(fills, .002, .0005, ev["horizons"]).empty


def test_halted_entire_window_preserves_exit_schema():
    d, cfg = data(), events.cfg()
    for mode in ("A", "B", "C"):
        def trades():
            return exit_rules.simulate(d, mode, cfg["execution"]["us"],
                                       cfg["exit_rules"], d["P"]["close"])

        d["halted"].iloc[:] = False
        valid = trades()
        d["halted"].iloc[:] = True
        empty = trades()
        assert not valid.empty and empty.empty
        assert empty.columns.equals(valid.columns)
