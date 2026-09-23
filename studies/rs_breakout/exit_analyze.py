"""청산 규칙 단계 통계: 매매당 평균 중심 + 진입월 클러스터 부트스트랩 CI + 판정.

입력: output/rs_breakout/exit_trades_{kr,us}.csv (exit_rules.py)
출력: studies/rs_breakout/results/exit_tables_{kr,us}.md (커밋)

지표 정의
  수익률: 비용 후 = 청산가/체결가 - 1 - 왕복 비용 (체결가·청산가에 슬리피지 반영). 비용 전은 모두 0
  승률: 비용 후 수익률 > 0
  이익/손실 비: 이긴 매매 평균 수익 ÷ 진 매매 평균 손실(절댓값)
  기대값(R): 평균 수익률 ÷ 0.08
  갭 손실(1R 초과): 청산가 < 계획 손절 체결가(손절가 × (1 - 손절 슬리피지)). 정상 손절도 슬리피지·
    비용 때문에 -8%를 조금 넘으므로, '갭 하락 때문에' 1R보다 크게 잃은 매매만 세려고 가격으로 판정한다
  손절 후 회복: 손절 다음 날부터 20거래일 안에 종가 >= 원래 체결가 (창 부족분 제외)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import paths
from studies.rs_breakout.analyze import Boot, _ci, cfg, pct, rate

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REASONS = [("stop", "손절"), ("trend", "추세 이탈"), ("b_rule", "B 체결일 규칙"), ("max_hold", "최대 보유"),
           ("data_end", "데이터 끝"), ("delisted", "상장폐지")]


def load(label: str, c: dict) -> pd.DataFrame:
    t = pd.read_csv(paths()["output_dir"] / "rs_breakout" / f"exit_trades_{label}.csv",
                    dtype={"code": str}, parse_dates=["reg_date", "ref_date", "entry_date", "exit_date"])
    a = c["analyze"]
    t["rs_bin"] = pd.cut(t["rs"], a["rs_bins"], right=False, labels=a["rs_labels"])
    t["month"] = t["entry_date"].dt.to_period("M")
    t["win"] = (t["ret"] > 0).astype(float)
    t["recovered"] = t["recovered"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
    sslip = t["slip"] * 0 + np.where(t["cost"] == "before", 0.0, c["execution"][label]["stop_slippage"])
    t["gap_loss"] = (t["exit_px"] < t["stop_px"] * (1 - sslip) * (1 - 1e-9)).astype(float)
    return t


def stats(g: pd.DataFrame, r_unit: float, top_n: int = None) -> dict:
    r = g["ret"]
    wins, losses = r[r > 0], r[r <= 0]
    d = {"n": len(g), "mean": r.mean(), "median": r.median(), "win": g["win"].mean(),
         "wl": wins.mean() / abs(losses.mean()) if len(wins) and len(losses) and losses.mean() != 0 else np.nan,
         "exp_r": r.mean() / r_unit, "gap_loss": g["gap_loss"].mean(), "max_loss_r": r.min() / r_unit,
         "hold_mean": g["hold_days"].mean(), "hold_median": g["hold_days"].median(),
         "stop": (g["reason"] == "stop").mean(),
         "recovered": g.loc[g["reason"] == "stop", "recovered"].mean()}
    for k, _ in REASONS:
        d[f"reason_{k}"] = (g["reason"] == k).mean()
    if top_n:
        d["mean_ex_top"] = r.drop(r.nlargest(top_n).index).mean()
    return d


def overall_table(t: pd.DataFrame, c: dict) -> str:
    er = c["exit_rules"]
    lines = ["| 진입 | 비용 | 매매 | 평균 | 중앙값 | 승률 | 이익/손실 비 | 기대값(R) | 갭 손실(>1R) | 최대 손실(R) | "
             f"보유일 평균/중앙 | 상위 {er['top_n_exclude']}건 제외 평균 | "
             + " | ".join(n for _, n in REASONS) + " |",
             "| --- | --- |" + " ---: |" * (10 + len(REASONS))]
    for m in er["entries"]:
        for cost, cn in (("before", "비용 전"), ("after", "비용 후")):
            g = t[(t["mode"] == m) & (t["cost"] == cost)]
            s = stats(g, er["r_unit"], er["top_n_exclude"])
            lines.append(f"| {m} | {cn} | {s['n']:,} | {pct(s['mean'], 2)} | {pct(s['median'], 2)} | {rate(s['win'])} | "
                         f"{s['wl']:.2f} | {s['exp_r']:+.3f} | {s['gap_loss']:.1%} | {s['max_loss_r']:.2f} | "
                         f"{s['hold_mean']:.1f} / {s['hold_median']:.0f} | {pct(s['mean_ex_top'], 2)} | "
                         + " | ".join(f"{s['reason_' + k]:.1%}" for k, _ in REASONS) + " |")
    return "\n".join(lines)


def rs_table(g: pd.DataFrame, c: dict) -> str:
    er, a = c["exit_rules"], c["analyze"]
    lines = ["| RS | 매매 | 평균 | 중앙값 | 승률 | 이익/손실 비 | 기대값(R) | 손절 비율 | 손절 후 20일 내 회복 | "
             "갭 손실(>1R) | 보유일 평균 |",
             "| --- |" + " ---: |" * 10]
    for b in a["rs_labels"]:
        s = stats(g[g["rs_bin"] == b], er["r_unit"])
        if s["n"] == 0:
            continue
        lines.append(f"| {b} | {s['n']:,} | {pct(s['mean'], 2)} | {pct(s['median'], 2)} | {rate(s['win'])} | "
                     f"{s['wl']:.2f} | {s['exp_r']:+.3f} | {s['stop']:.0%} | {rate(s['recovered'])} | "
                     f"{s['gap_loss']:.1%} | {s['hold_mean']:.1f} |")
    return "\n".join(lines)


def diff(boot: Boot, df: pd.DataFrame, m_hi: np.ndarray, m_lo: np.ndarray, lv: float) -> dict:
    r, w = df["ret"].to_numpy(float), df["win"].to_numpy(float)
    dm = boot.mean(m_hi, r) - boot.mean(m_lo, r)
    dmed = boot.median(m_hi, r) - boot.median(m_lo, r)
    dw = boot.mean(m_hi, w) - boot.mean(m_lo, w)
    return {"n_hi": int(m_hi.sum()), "n_lo": int(m_lo.sum()),
            "mean": df["ret"][m_hi].mean() - df["ret"][m_lo].mean(), "mean_ci": _ci(dm, lv),
            "median": df["ret"][m_hi].median() - df["ret"][m_lo].median(), "median_ci": _ci(dmed, lv),
            "win": df["win"][m_hi].mean() - df["win"][m_lo].mean(), "win_ci": _ci(dw, lv)}


def rs_verdict(d: dict, min_n: int) -> str:
    if min(d["n_hi"], d["n_lo"]) < min_n:
        return "판단 불가(표본 부족)"
    return "근거 있다" if d["mean_ci"][0] > 0 and d["win"] > 0 else "근거 없다"


def entry_verdict(d: dict, min_n: int, name: str) -> str:
    """사용자 지정 문구: CI > 0 이면 '근거 있다', 0 포함이면 '근거 없다', 30건 미만이면 '판단 불가'.
    CI 전체가 0 아래인 경우는 규칙에 없어 '근거 없다'로 두고 반대 방향임을 덧붙인다."""
    if min(d["n_hi"], d["n_lo"]) < min_n:
        return "판단 불가(표본 부족)"
    if d["mean_ci"][0] > 0:
        return f"{name}가 낫다는 근거 있다"
    if d["mean_ci"][1] < 0:
        return f"{name}가 낫다는 근거 없다 (오히려 A가 유의하게 낫다)"
    return f"{name}가 낫다는 근거 없다"


def fmt_diff(d: dict) -> str:
    return (f"{pct(d['mean'], 2)} [{pct(d['mean_ci'][0], 2)}, {pct(d['mean_ci'][1], 2)}] | "
            f"{pct(d['median'], 2)} [{pct(d['median_ci'][0], 2)}, {pct(d['median_ci'][1], 2)}] | "
            f"{d['win'] * 100:+.1f}%p [{d['win_ci'][0] * 100:+.1f}, {d['win_ci'][1] * 100:+.1f}]")


def analyze_market(label: str, title: str, c: dict) -> tuple[str, dict]:
    er, a = c["exit_rules"], c["analyze"]
    lv, nb, seed = a["ci"], a["bootstrap_n"], a["bootstrap_seed"]
    t = load(label, c)
    main = t[t["cost"].isin(["before", "after"])]
    out = [f"## {title}", "", "### 1. 진입 방식별 전체 성과 (비용 전·후)", "", overall_table(main, c), ""]
    amb = t[(t["cost"] == "after") & t["mode"].isin(["A", "B"])].groupby("mode")["ambiguous_fill_day"].sum()
    out += [f"체결일 처리 규칙 때문에 판정이 달라질 수 있는 매매(A·B, 시가 < 트리거이면서 체결일 저가 ≤ 손절가, 비용 후): "
            + ", ".join(f"{m} {int(v):,}건" for m, v in amb.items()), ""]
    summary = {"rs": {}, "entry": {}}

    out += ["### 2. RS 구간별 성과 (비용 후)", ""]
    for m in er["entries"]:
        g = t[(t["mode"] == m) & (t["cost"] == "after")].reset_index(drop=True)
        out += [f"**{m}안** (RS 결측 {int(g['rs'].isna().sum())}건 제외)", "", rs_table(g, c), ""]

    out += ["### 3. 판정: RS≥90 vs RS<80, 매매당 평균 수익률(비용 후)", "",
            "진입월 단위 클러스터 부트스트랩 5,000회. 판정 규칙은 기존과 같고 비교 지표만 평균으로 바꿨다.", "",
            "| 진입 | n (≥90 / <80) | 평균 차이 [95% CI] | 중앙값 차이 [95% CI] (참고) | 승률 차이 [95% CI] | 판정 |",
            "| --- | --- | --- | --- | --- | --- |"]
    for m in er["entries"]:
        g = t[(t["mode"] == m) & (t["cost"] == "after")].reset_index(drop=True)
        boot = Boot(g["month"], nb, seed)
        d = diff(boot, g, (g["rs_bin"] == a["conclusion_high"]).to_numpy(),
                 (g["rs"] < a["conclusion_low_max"]).to_numpy(), lv)
        v = rs_verdict(d, a["min_events"])
        summary["rs"][m] = (d, v)
        out.append(f"| {m} | {d['n_hi']:,} / {d['n_lo']:,} | {fmt_diff(d)} | **{v}** |")
    out.append("")

    out += ["### 4. 진입 방식 비교 (매매당 평균 수익률, 비용 후)", "",
            "A·B·C 매매를 합쳐 진입월을 한 번에 복원추출(5,000회)하고, 표본마다 뽑힌 월에 속한 각 방식의 매매로 "
            "평균을 따로 낸 뒤 차이를 계산했다.", "",
            "| 비교 | n | 평균 차이 [95% CI] | 중앙값 차이 [95% CI] | 승률 차이 [95% CI] | 판정 |",
            "| --- | --- | --- | --- | --- | --- |"]
    allm = t[t["cost"] == "after"].reset_index(drop=True)
    boot = Boot(allm["month"], nb, seed)
    for hi, lo in er["compare_pairs"]:
        d = diff(boot, allm, (allm["mode"] == hi).to_numpy(), (allm["mode"] == lo).to_numpy(), lv)
        v = entry_verdict(d, a["min_events"], hi)
        summary["entry"][f"{hi}-{lo}"] = (d, v)
        out.append(f"| {hi} − {lo} | {d['n_hi']:,} / {d['n_lo']:,} | {fmt_diff(d)} | **{v}** |")
    out.append("")

    sens = t[(t["mode"] == "A") & ((t["cost"] == "sens") | (t["cost"] == "after"))]
    if (t["cost"] == "sens").any():
        out += ["### 5. 민감도: A안 돌파 매수 슬리피지 (손절 슬리피지·왕복 비용은 기본값, 판정 아님)", "",
                "| 슬리피지 | 매매 | 평균 | 중앙값 | 승률 | 기대값(R) | RS≥90 − <80 평균 차이 [95% CI] |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for sl in c["execution"]["sensitivity_breakout_slippage"]:
            g = sens[np.isclose(sens["slip"], sl)].reset_index(drop=True)
            s = stats(g, er["r_unit"])
            boot = Boot(g["month"], nb, seed)
            d = diff(boot, g, (g["rs_bin"] == a["conclusion_high"]).to_numpy(),
                     (g["rs"] < a["conclusion_low_max"]).to_numpy(), lv)
            mark = " (기본값)" if np.isclose(sl, c["execution"][label]["breakout_slippage"]) else ""
            out.append(f"| {sl:.1%}{mark} | {s['n']:,} | {pct(s['mean'], 2)} | {pct(s['median'], 2)} | "
                       f"{rate(s['win'])} | {s['exp_r']:+.3f} | {pct(d['mean'], 2)} "
                       f"[{pct(d['mean_ci'][0], 2)}, {pct(d['mean_ci'][1], 2)}] |")
        out.append("")
    return "\n".join(out), summary


def main():
    c = cfg()
    RES.mkdir(exist_ok=True)
    for label, title in (("kr", "국장 (본 분석)"), ("us", "미장 (참고)")):
        md, sm = analyze_market(label, title, c)
        (RES / f"exit_tables_{label}.md").write_text(md + "\n", encoding="utf-8")
        print(label, {m: (round(d["mean"] * 100, 2), [round(x * 100, 2) for x in d["mean_ci"]], v)
                      for m, (d, v) in sm["rs"].items()})
        print(label, {k: (round(d["mean"] * 100, 2), [round(x * 100, 2) for x in d["mean_ci"]], v)
                      for k, (d, v) in sm["entry"].items()})


if __name__ == "__main__":
    main()
