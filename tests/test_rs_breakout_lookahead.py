"""미래참조 검사: 데이터를 과거 시점 X에서 잘라 돌린 결과와 전체 데이터로 돌린 결과가
X 이전 체결 이벤트의 '체결 전 변수'에서 같아야 한다.

가격 수준은 수정 배수를 최종일에 고정하므로 두 실행에서 다를 수 있다. 그래서 비율 변수
(고점 대비, RS, 갭 크기 등)와 날짜·불리언만 비교한다.

실데이터가 필요해 느리다(수십 초). 실행: .venv/Scripts/python -m pytest tests -q
"""
import copy

import pandas as pd
import pytest

from studies.rs_breakout import events as E

PRE_FILL = ["code", "reg_date", "fill_date", "reg_ratio", "rs", "gap", "close_above_trigger",
            "regime_up", "rsl_lead"]
CUT = "2015-06-30"


def _compare(full: pd.DataFrame, cut: pd.DataFrame):
    f = full[full["fill_date"] <= CUT][PRE_FILL].reset_index(drop=True)
    c = cut[PRE_FILL].reset_index(drop=True)
    assert len(f) == len(c) and len(f) > 100
    pd.testing.assert_frame_equal(f.drop(columns=["reg_ratio", "rs"]), c.drop(columns=["reg_ratio", "rs"]),
                                  check_dtype=False)
    assert (f["reg_ratio"] - c["reg_ratio"]).abs().max() < 1e-4
    assert ((f["rs"] - c["rs"]).abs().fillna(0) <= 1).all()   # 수정 배수 부동소수 오차로 반올림 경계 1점 허용
    assert ((f["rs"] - c["rs"]).abs() > 0).mean() < 0.01


@pytest.fixture(scope="module")
def cfg():
    return E.cfg()


def test_kr_no_lookahead(cfg):
    full, _ = E.build_kr(cfg)
    c2 = copy.deepcopy(cfg)
    c2["events"]["kr_end"] = CUT
    cut, _ = E.build_kr(c2)
    _compare(full, cut)


def test_us_no_lookahead(cfg):
    full, _ = E.build_us(cfg)
    c2 = copy.deepcopy(cfg)
    c2["events"]["us_end"] = CUT
    cut, _ = E.build_us(c2)
    _compare(full, cut)
