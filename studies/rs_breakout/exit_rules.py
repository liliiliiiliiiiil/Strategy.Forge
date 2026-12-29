"""청산 규칙 단계: 같은 후보·트리거로 진입 방식 A·B·C를 매매 단위로 시뮬레이션한다.

진입 (config exit_rules.* / execution.*, 이 값으로 한 번만 돌림):
  A: 유효기간(등록 다음 거래일 ~ 등록일 + 30달력일) 안에 고가 >= 트리거인 첫날 체결.
     체결가 = max(시가, 트리거) × (1 + 돌파 매수 슬리피지). 시가 >= 트리거면 갭 체결
  B: A와 같은 진입 + 체결일 종가 < 트리거면 다음 날 시가 청산
  C: 유효기간 안에 종가 >= 트리거인 날(신호일) 다음 거래일 시가에 매수 (슬리피지 없음)

청산 (공통):
  1. 손절: 손절가 = 체결가 × stop_ratio. 저가 <= 손절가면 min(시가, 손절가) × (1 - 손절 슬리피지)
  2. 추세 이탈: 종가 < MA20(그날까지 종가, 거래정지일 제외)이면 다음 날 시가
  3. 최대 보유: 체결일 = 1일째, max_hold_days째 종가 후 다음 날 시가
  4. 가격이 더 없으면 마지막 종가 (data_end / delisted)

하루 처리 순서: ① 예약된 시가 청산 → 그날 끝 ② 장중 손절 ③ 종가 판정(B 규칙·추세 이탈·최대 보유 → 예약)
체결일: C·갭 체결은 저가로 손절 확인. A·B 비갭은 종가 <= 손절가일 때만 손절가 × (1 - 손절 슬리피지).
       추세 이탈은 A·B 다음 날 종가부터, C는 체결일 종가부터.
거래정지일(시가·고가·저가 NaN)은 판정·보유일에서 건너뛰고 재개 첫날 시가부터 다시 적용한다.
중복: 한 종목 한 포지션. 새 진입은 직전 청산일 다음 날부터, 직전 진입 후 dedup_days 거래일 이내 제외.
RS 등 진입 전 변수: A·B는 체결 전일, C는 신호일 종가.

포트폴리오 제약(동시 보유 한도·현금)은 넣지 않는다 — 매매 단위로만 본다.

출력: output/rs_breakout/exit_trades_{kr,us}.csv (모든 방식·비용 설정의 매매)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import tfb
from common.config import paths
from studies.rs_breakout import events as E


def out_dir() -> Path:
    d = paths()["output_dir"] / "rs_breakout"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _entries(mode: str, i_list, o, h, c, halted, trg, win_end, cfg) -> dict:
    """등록 건마다 진입일을 찾는다. 반환: {진입일 인덱스: (등록 인덱스, 신호·기준일 인덱스)}.
    같은 진입일이면 가장 최근 등록 건이 남는다 (i_list 오름차순)."""
    out = {}
    n = len(c)
    for i in i_list:
        lo, hi = i + 1, win_end[i]
        if lo > hi:
            continue
        T = trg[i]
        if mode in ("A", "B"):
            hit = np.flatnonzero((h[lo:hi + 1] >= T) & ~halted[lo:hi + 1])
            if hit.size == 0:
                continue
            j = lo + hit[0]
            out[j] = (i, j - 1)
        else:
            ok = (c[lo:hi + 1] >= T) & ~halted[lo:hi + 1]
            hit = np.flatnonzero(ok)
            if hit.size == 0:
                continue
            s = lo + hit[0]
            nxt = np.flatnonzero(~halted[s + 1:] & np.isfinite(o[s + 1:]))
            if nxt.size == 0:
                continue
            out[s + 1 + nxt[0]] = (i, s)
    return out


def _trade(mode, e, T, o, h, l, c, ma, halted, last_idx, x, er):
    """진입 인덱스 e부터 청산까지. 반환: dict."""
    bslip, sslip = x["breakout_slippage"], x["stop_slippage"]
    if mode == "C":
        px, gap = o[e], None
    else:
        gap = bool(o[e] >= T)
        px = max(o[e], T) * (1 + bslip)
    stop = px * er["stop_ratio"]
    held, pending = 0, None
    ambiguous = False
    for k in range(e, last_idx + 1):
        if halted[k]:
            continue
        if k > e:
            if pending:
                return dict(exit_i=k, exit_px=o[k], reason=pending, held=held, px=px, stop=stop,
                            gap=gap, ambiguous=ambiguous)
            held += 1
            if l[k] <= stop:
                return dict(exit_i=k, exit_px=min(o[k], stop) * (1 - sslip), reason="stop", held=held,
                            px=px, stop=stop, gap=gap, ambiguous=ambiguous)
        else:
            held = 1
            if mode == "C" or gap:
                if l[k] <= stop:
                    return dict(exit_i=k, exit_px=min(o[k], stop) * (1 - sslip), reason="stop", held=held,
                                px=px, stop=stop, gap=gap, ambiguous=False)
            else:
                ambiguous = bool(l[k] <= stop)
                if c[k] <= stop:
                    return dict(exit_i=k, exit_px=stop * (1 - sslip), reason="stop", held=held,
                                px=px, stop=stop, gap=gap, ambiguous=ambiguous)
        # 종가 판정 → 다음 날 시가 청산 예약 (사유 우선순위: B 규칙 > 추세 이탈 > 최대 보유)
        if mode == "B" and k == e and c[k] < T:
            pending = "b_rule"
        elif (mode == "C" or k > e) and np.isfinite(ma[k]) and c[k] < ma[k]:
            pending = "trend"
        elif held >= er["max_hold_days"]:
            pending = "max_hold"
    reason = "data_end" if last_idx == len(c) - 1 else "delisted"
    return dict(exit_i=last_idx, exit_px=c[last_idx], reason=reason, held=held, px=px, stop=stop,
                gap=gap, ambiguous=ambiguous)


def simulate(D: dict, mode: str, x: dict, er: dict, ma: pd.DataFrame) -> pd.DataFrame:
    P, halted_p = D["P"], D["halted"]
    dates = P["close"].index
    start_i = dates.searchsorted(pd.Timestamp(D["start"]))
    win_end = dates.searchsorted(dates + pd.Timedelta(days=er["order_valid_calendar_days"]), side="right") - 1
    cand = D["cand"].loc[:, D["cand"].iloc[start_i:].any()]
    rows = []
    for code in cand.columns:
        o, h, l, c = (P[k][code].to_numpy(float) for k in ("open", "high", "low", "close"))
        halted = E.unavailable(o, h, halted_p[code].to_numpy(bool))
        fin = np.flatnonzero(np.isfinite(c))
        if fin.size == 0:
            continue
        last_idx = fin[-1]
        trg = D["trigger"][code].to_numpy(float)
        mav = ma[code].to_numpy(float)
        i_list = np.flatnonzero(cand[code].to_numpy(bool))
        i_list = i_list[i_list >= start_i]
        ents = _entries(mode, i_list, o, h, c, halted, trg, win_end, er)
        last_exit, last_entry = -1, -10 ** 9
        for e in sorted(ents):
            if e <= last_exit or e - last_entry <= er["dedup_days"] or e > last_idx:
                continue
            i, ref = ents[e]
            t = _trade(mode, e, trg[i], o, h, l, c, mav, halted, last_idx, x, er)
            last_exit, last_entry = t["exit_i"], e
            k = t["exit_i"]
            rec = {"code": code, "mode": mode, "reg_date": dates[i], "ref_date": dates[ref],
                   "entry_date": dates[e], "exit_date": dates[k], "trigger": trg[i],
                   "entry_px": t["px"], "entry_vs_trigger": t["px"] / trg[i], "stop_px": t["stop"],
                   "exit_px": t["exit_px"], "reason": t["reason"], "hold_days": t["held"],
                   "gap": t["gap"], "ambiguous_fill_day": t["ambiguous"],
                   "rs": D["rs"][code].iat[ref], "regime_up": D["regime_up"][code].iat[ref],
                   "reg_ratio": D["ratio"][code].iat[i]}
            gross = t["exit_px"] / t["px"] - 1
            rec["ret_gross"] = gross
            rec["ret"] = gross - x["roundtrip_cost"]
            rec["recovered"] = np.nan
            if t["reason"] == "stop":
                # 손절 다음 날부터 recovery_days 거래일 안에 종가 >= 원래 체결가. 창이 모자라면
                # 회복을 이미 봤을 때만 True, 아니면 판정 불가(NaN)
                end = k + er["recovery_days"]
                w = [q for q in range(k + 1, min(end, last_idx) + 1) if not halted[q]]
                if w and np.any(c[w] >= t["px"]):
                    rec["recovered"] = True
                elif end <= last_idx:
                    rec["recovered"] = False
            rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=[
            "code", "name", "market", "mode", "reg_date", "ref_date", "entry_date", "exit_date",
            "trigger", "entry_px", "entry_vs_trigger", "stop_px", "exit_px", "reason", "hold_days",
            "gap", "ambiguous_fill_day", "rs", "regime_up", "reg_ratio", "ret_gross", "ret", "recovered",
        ])
    df.insert(1, "name", D["name_of"](df["code"]).to_numpy())
    df.insert(2, "market", [D["market_of"](d, k) for d, k in zip(df["entry_date"], df["code"])])
    return df.sort_values(["entry_date", "code"]).reset_index(drop=True)


def ma_panel(D: dict, n: int) -> pd.DataFrame:
    """그날까지 종가로 계산한 n일 이동평균. 거래정지일은 엔진 규칙대로 계산에서 뺀다."""
    return tfb.indicators().moving_average(D["P"]["close"].where(~D["halted"]), n)


ZERO = {"breakout_slippage": 0.0, "stop_slippage": 0.0, "roundtrip_cost": 0.0}


def run_market(label: str, c: dict, D: dict = None) -> pd.DataFrame:
    D = D or (E.prepare_kr(c) if label == "kr" else E.prepare_us(c))
    er, x = c["exit_rules"], c["execution"][label]
    ma = ma_panel(D, er["trend_ma"])
    out = []
    for mode in er["entries"]:
        for cost_label, xx in (("after", x), ("before", ZERO)):
            t = simulate(D, mode, xx, er, ma)
            t.insert(0, "cost", cost_label)
            t.insert(1, "slip", xx["breakout_slippage"])
            out.append(t)
    if label == "kr":   # 국장 A만 돌파 매수 슬리피지 민감도 (손절 슬리피지·비용은 기본값)
        for sl in c["execution"]["sensitivity_breakout_slippage"]:
            if sl == x["breakout_slippage"]:
                continue
            t = simulate(D, "A", dict(x, breakout_slippage=sl), er, ma)
            t.insert(0, "cost", "sens")
            t.insert(1, "slip", sl)
            out.append(t)
    return pd.concat(out, ignore_index=True)


def main():
    c = E.cfg()
    od = out_dir()
    for label in ("kr", "us"):
        t = run_market(label, c)
        t.to_csv(od / f"exit_trades_{label}.csv", index=False, encoding="utf-8-sig")
        if t.empty:
            print(label, "체결 0건")
            continue
        g = t[t["cost"] == "after"].groupby("mode")
        print(label, g.size().to_dict(), g["ret"].mean().round(4).to_dict(),
              t[t["cost"] == "after"].groupby(["mode", "reason"]).size().unstack(fill_value=0).to_dict("index"))


if __name__ == "__main__":
    main()
