"""이벤트 → 구간별 통계(중앙값 중심, 월 클러스터 부트스트랩 CI) + RS 분포 히스토그램 + 결론.

입력: output/rs_breakout/events_{kr,us}.csv (events.py)
출력: studies/rs_breakout/results/*.md (커밋), studies/rs_breakout/figures/rs_hist_*.png (커밋)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import load_yaml, paths

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
INK, INK2, SURFACE, BAR = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6"


def cfg() -> dict:
    return load_yaml(HERE / "config.yaml")


def load(label: str, c: dict) -> pd.DataFrame:
    e = pd.read_csv(paths()["output_dir"] / "rs_breakout" / f"events_{label}.csv",
                    dtype={"code": str}, parse_dates=["reg_date", "fill_date", "rsl_lead_date"])
    a = c["analyze"]
    e["rs_bin"] = pd.cut(e["rs"], a["rs_bins"], right=False, labels=a["rs_labels"])
    e["dist_bin"] = pd.cut(e["reg_ratio"], a["dist_bins"], right=False, labels=a["dist_labels"])
    e.loc[e["reg_ratio"] >= a["dist_bins"][-2], "dist_bin"] = a["dist_labels"][-1]
    e["month"] = e["fill_date"].dt.to_period("M")
    e["win"] = (e["r20"] > 0).where(e["r20"].notna())
    for col in ("fail", "gap", "close_above_trigger", "rsl_lead", "regime_up"):
        e[col] = e[col].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0, 1.0: 1.0, 0.0: 0.0})
    return e


# ── 월 클러스터 부트스트랩 ───────────────────────────────────
class Boot:
    """체결월을 복원추출해 같은 달 이벤트를 통째로 넣고 뺀다. 이벤트가 시기적으로 몰리므로
    이벤트 단위 부트스트랩보다 CI가 넓고 정직하다. 모든 그룹이 같은 추출을 공유해 그룹 간
    차이의 CI도 같은 추출에서 계산한다."""

    def __init__(self, months: pd.Series, n: int, seed: int):
        self.codes, uniq = pd.factorize(months)
        rng = np.random.default_rng(seed)
        self.w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n)  # (n, M)

    def median(self, mask: np.ndarray, x: np.ndarray) -> np.ndarray:
        ok = mask & np.isfinite(x)
        v, m = x[ok], self.codes[ok]
        order = np.argsort(v)
        v, m = v[order], m[order]
        W = self.w[:, m]                                   # (n, k)
        cw = np.cumsum(W, axis=1)
        tot = cw[:, -1]
        idx = (cw < (tot / 2)[:, None]).sum(axis=1)
        out = v[np.minimum(idx, len(v) - 1)] if len(v) else np.full(len(W), np.nan)
        return np.where(tot > 0, out, np.nan)

    def mean(self, mask: np.ndarray, x: np.ndarray) -> np.ndarray:
        ok = mask & np.isfinite(x)
        W = self.w[:, self.codes[ok]]
        tot = W.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(tot > 0, (W * x[ok]).sum(axis=1) / tot, np.nan)


def _ci(draws: np.ndarray, level: float) -> tuple:
    lo, hi = np.nanquantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])
    return lo, hi


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{x * 100:+.{d}f}%"


def rate(x):
    return "-" if pd.isna(x) else f"{x * 100:.0f}%"


def group_table(e: pd.DataFrame, col: str, order: list, boot: Boot, a: dict) -> tuple[str, dict]:
    """한 변수의 그룹별 표. 반환: 마크다운 표, 그룹별 부트스트랩 draw (결론 계산용)."""
    lv = a["ci"]
    r20, win, fail = (e[k].to_numpy(float) for k in ("r20", "win", "fail"))
    head = ("| 구간 | 이벤트 | 5일 | 10일 | 20일 [95% CI] | 60일 | 승률(20일>0) [95% CI] | "
            "돌파 실패율 [95% CI] | MFE 60일 | MAE 60일 | 20일 평균(참고) |")
    lines = [head, "| --- | ---: | ---: | ---: | --- | ---: | --- | --- | ---: | ---: | ---: |"]
    draws = {}
    for g in order:
        m = (e[col] == g).to_numpy()
        sub = e[m]
        if len(sub) == 0:
            lines.append(f"| {g} | 0 | - | - | - | - | - | - | - | - | - |")
            continue
        dm, dw, df_ = boot.median(m, r20), boot.mean(m, win), boot.mean(m, fail)
        draws[g] = {"median": dm, "win": dw, "fail": df_, "mask": m}
        (ml, mh), (wl, wh), (fl, fh) = _ci(dm, lv), _ci(dw, lv), _ci(df_, lv)
        lines.append(
            f"| {g} | {len(sub):,} | {pct(sub['r5'].median())} | {pct(sub['r10'].median())} | "
            f"**{pct(sub['r20'].median())}** [{pct(ml)}, {pct(mh)}] | {pct(sub['r60'].median())} | "
            f"{rate(sub['win'].mean())} [{rate(wl)}, {rate(wh)}] | "
            f"{rate(sub['fail'].mean())} [{rate(fl)}, {rate(fh)}] | "
            f"{pct(sub['mfe'].median())} | {pct(sub['mae'].median())} | {pct(sub['r20'].mean())} |")
    return "\n".join(lines), draws


def diff_line(name: str, hi: dict, lo: dict, e: pd.DataFrame, a: dict) -> dict:
    lv = a["ci"]
    d_med = hi["median"] - lo["median"]
    d_win = hi["win"] - lo["win"]
    r20 = e["r20"]
    point = r20[hi["mask"]].median() - r20[lo["mask"]].median()
    wpoint = e["win"][hi["mask"]].mean() - e["win"][lo["mask"]].mean()
    return {"name": name, "point": point, "ci": _ci(d_med, lv), "win_point": wpoint,
            "win_ci": _ci(d_win, lv), "n_hi": int(hi["mask"].sum()), "n_lo": int(lo["mask"].sum())}


def verdict(d: dict, min_events: int) -> str:
    if d["n_hi"] < min_events or d["n_lo"] < min_events:
        return "판단 불가(표본 부족)"
    if d["ci"][0] > 0 and d["win_point"] > 0:
        return "근거 있다"
    return "근거 없다"


def hist(e: pd.DataFrame, label: str, title: str):
    FIG.mkdir(exist_ok=True)
    plt.rcParams["font.family"] = cfg()["charts"]["font"]
    rs = e["rs"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    bins = np.arange(0.5, 100.5, 2)
    ax.hist(rs, bins=bins, color=BAR, edgecolor=SURFACE, linewidth=1)
    for x in (70, 80, 90):
        ax.axvline(x - 0.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    shares = pd.cut(rs, [0, 70, 80, 90, 100], right=False).value_counts(normalize=True).sort_index()
    for (iv, s), xm in zip(shares.items(), (35, 75, 85, 95)):
        ax.text(xm, 1.02, f"{s:.0%}", transform=ax.get_xaxis_transform(), ha="center", color=INK, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("체결 전일 RS 점수 (1~99)", color=INK2)
    ax.set_ylabel("이벤트 수", color=INK2)
    ax.set_title(f"{title} — 체결 종목의 RS 분포 (n={len(rs):,}, 중앙값 {rs.median():.0f})",
                 color=INK, fontsize=11, loc="left", pad=18)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c2")
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / f"rs_hist_{label}.png", facecolor=SURFACE)
    plt.close(fig)
    return shares


def sensitivity(e: pd.DataFrame, label: str, c: dict, boot: Boot) -> list:
    """돌파 매수 슬리피지만 바꿨을 때 RS 구간 결과 (민감도, 판정 아님). 왕복 비용은 기본값 고정."""
    from studies.rs_breakout.events import apply_costs
    a, x = c["analyze"], c["execution"][label]
    lines = [f"### 민감도: 돌파 매수 슬리피지 (왕복 비용 {x['roundtrip_cost']:.2%} 고정, 판정 아님)", "",
             "| 슬리피지 | " + " | ".join(f"{g} 20일 중앙값 / 승률" for g in a["rs_labels"])
             + " | ≥90 − <80 중앙값 차이 [95% CI] | 승률 차이 |",
             "| --- |" + " --- |" * (len(a["rs_labels"]) + 2)]
    lo_mask = (e["rs"] < a["conclusion_low_max"]).to_numpy()
    hi_mask = (e["rs_bin"] == a["conclusion_high"]).to_numpy()
    for sl in c["execution"]["sensitivity_breakout_slippage"]:
        n = apply_costs(e, sl, x["roundtrip_cost"], c["events"]["horizons"])
        n["win"] = (n["r20"] > 0).where(n["r20"].notna()).astype(float)
        cells = [f"{pct(n.loc[n['rs_bin'] == g, 'r20'].median())} / {rate(n.loc[n['rs_bin'] == g, 'win'].mean())}"
                 for g in a["rs_labels"]]
        r20, win = n["r20"].to_numpy(float), n["win"].to_numpy(float)
        hi = {"median": boot.median(hi_mask, r20), "win": boot.mean(hi_mask, win), "mask": hi_mask}
        lo = {"median": boot.median(lo_mask, r20), "win": boot.mean(lo_mask, win), "mask": lo_mask}
        d = diff_line("", hi, lo, n, a)
        mark = " (기본값)" if sl == x["breakout_slippage"] else ""
        lines.append(f"| {sl:.1%}{mark} | " + " | ".join(cells)
                     + f" | {pct(d['point'])} [{pct(d['ci'][0])}, {pct(d['ci'][1])}] | {d['win_point'] * 100:+.1f}%p |")
    return lines + [""]


def analyze_market(label: str, title: str, c: dict) -> str:
    a = c["analyze"]
    e = load(label, c)
    boot = Boot(e["month"], a["bootstrap_n"], a["bootstrap_seed"])
    shares = hist(e, label, title)
    out = [f"## {title}", ""]
    n_na = int(e["rs"].isna().sum())
    trunc = e["truncated"].fillna("").value_counts().to_dict()
    out += [f"- 이벤트 {len(e):,}건 ({e['fill_date'].min():%Y-%m-%d} ~ {e['fill_date'].max():%Y-%m-%d}), "
            f"체결월 {e['month'].nunique()}개",
            f"- RS 결측(상장 252거래일 미만) {n_na}건은 RS 표에서 빠진다",
            f"- 60일 창 부족: 데이터 끝 {trunc.get('data_end', 0)}건, 상장폐지 {trunc.get('delisted', 0)}건 "
            "(해당 지표에서만 제외)",
            f"- RS 분포: <70 {shares.iloc[0]:.0%}, 70~80 {shares.iloc[1]:.0%}, "
            f"80~90 {shares.iloc[2]:.0%}, ≥90 {shares.iloc[3]:.0%} · 중앙값 {e['rs'].median():.0f}",
            "", f"![RS 분포](../figures/rs_hist_{label}.png)", ""]

    out += ["### RS 구간별 (핵심)", ""]
    t, dr = group_table(e, "rs_bin", a["rs_labels"], boot, a)
    out += [t, ""]
    lo_mask = (e["rs"] < a["conclusion_low_max"]).to_numpy()
    lo = {"median": boot.median(lo_mask, e["r20"].to_numpy(float)),
          "win": boot.mean(lo_mask, e["win"].to_numpy(float)), "mask": lo_mask}
    diffs = [diff_line("≥90 − <80", dr[a["conclusion_high"]], lo, e, a),
             diff_line("80~90 − <80 (참고)", dr["80-90"], lo, e, a)]
    out += ["| 비교 | n (앞/뒤) | 20일 중앙값 차이 [95% CI] | 승률 차이 [95% CI] |",
            "| --- | --- | --- | --- |"]
    for d in diffs:
        out.append(f"| {d['name']} | {d['n_hi']:,} / {d['n_lo']:,} | {pct(d['point'])} "
                   f"[{pct(d['ci'][0])}, {pct(d['ci'][1])}] | {d['win_point'] * 100:+.1f}%p "
                   f"[{d['win_ci'][0] * 100:+.1f}, {d['win_ci'][1] * 100:+.1f}] |")
    v = verdict(diffs[0], a["min_events"])
    x = c["execution"][label]
    out += ["", f"**사전 고정 규칙에 따른 판정: {v}** (돌파 매수 슬리피지 {x['breakout_slippage']:.1%}, "
            f"왕복 비용 {x['roundtrip_cost']:.2%})", ""]
    out += sensitivity(e, label, c, boot)

    out += ["### 시장 국면별 RS 구간 (체결 전일 지수가 200일선 위/아래)", ""]
    regime_verdicts = {}
    for rg, name in ((1.0, "지수 200일선 위"), (0.0, "지수 200일선 아래")):
        sub = e[e["regime_up"] == rg].reset_index(drop=True)
        b2 = Boot(sub["month"], a["bootstrap_n"], a["bootstrap_seed"])
        t2, dr2 = group_table(sub, "rs_bin", a["rs_labels"], b2, a)
        lm = (sub["rs"] < a["conclusion_low_max"]).to_numpy()
        lo2 = {"median": b2.median(lm, sub["r20"].to_numpy(float)),
               "win": b2.mean(lm, sub["win"].to_numpy(float)), "mask": lm}
        if a["conclusion_high"] in dr2:
            d2 = diff_line("≥90 − <80", dr2[a["conclusion_high"]], lo2, sub, a)
            regime_verdicts[name] = (d2, verdict(d2, a["min_events"]))
            dtxt = (f"≥90 − <80: 20일 중앙값 차이 {pct(d2['point'])} [{pct(d2['ci'][0])}, {pct(d2['ci'][1])}], "
                    f"승률 차이 {d2['win_point'] * 100:+.1f}%p → {regime_verdicts[name][1]}")
        else:
            dtxt = "≥90 구간 없음"
        out += [f"**{name}** (이벤트 {len(sub):,}건)", "", t2, "", dtxt, ""]

    out += ["### 보조 비교", ""]
    aux = [("dist_bin", a["dist_labels"], "후보 등록 시 고점 대비 거리", None),
           ("gap", [1.0, 0.0], "갭 체결 vs 일반 체결 (사후 분류)", {1.0: "갭 체결", 0.0: "일반 체결"}),
           ("close_above_trigger", [1.0, 0.0], "체결일 종가 위치 (사후 분류)",
            {1.0: "종가 ≥ 트리거", 0.0: "종가 < 트리거 (장중 돌파 후 밀림)"}),
           ("rsl_lead", [1.0, 0.0], "RS 라인 선행 신고가 (체결 전 20거래일)",
            {1.0: "선행 있음", 0.0: "선행 없음"}),
           ("regime_up", [1.0, 0.0], "시장 국면 (전체)", {1.0: "200일선 위", 0.0: "200일선 아래"})]
    for col, order, name, rename in aux:
        tmp = e.copy()
        if rename:
            tmp[col] = tmp[col].map(rename)
            order = [rename[o] for o in order]
        t, _ = group_table(tmp, col, order, boot, a)
        out += [f"**{name}**", "", t, ""]
        if col == "gap":
            g = e[e["gap"] == 1.0]["gap_pct"]
            out += [f"갭 체결의 갭 크기: 중앙값 {g.median() * 100:.1f}%, 90분위 {g.quantile(0.9) * 100:.1f}%", ""]
        if col != "regime_up":
            rows = ["| 국면 | " + " | ".join(str(o) for o in order) + " |",
                    "| --- |" + " --- |" * len(order)]
            for rg, rn in ((1.0, "200일선 위"), (0.0, "200일선 아래")):
                cells = []
                for o in order:
                    s = tmp[(tmp[col] == o) & (e["regime_up"] == rg)]
                    cells.append(f"{pct(s['r20'].median())} / {rate(s['win'].mean())} (n={len(s):,})")
                rows.append(f"| {rn} | " + " | ".join(cells) + " |")
            out += ["국면별 유지 여부 — 20일 중앙값 / 승률 (n):", "", *rows, ""]

    summary = {"verdict": v, "diffs": diffs, "regime": regime_verdicts, "n": len(e),
               "rs_median": e["rs"].median(), "shares": shares}
    return "\n".join(out), summary


def main():
    c = cfg()
    RES.mkdir(exist_ok=True)
    summaries = {}
    for label, title in (("kr", "국장 (본 분석)"), ("us", "미장 (참고)")):
        md, sm = analyze_market(label, title, c)
        (RES / f"tables_{label}.md").write_text(md + "\n", encoding="utf-8")
        summaries[label] = sm
        d = sm["diffs"][0]
        print(f"{label}: n={sm['n']:,} RS중앙값={sm['rs_median']:.0f} 판정={sm['verdict']} "
              f"diff={d['point']*100:+.2f}% CI=[{d['ci'][0]*100:+.2f}, {d['ci'][1]*100:+.2f}] "
              f"win={d['win_point']*100:+.1f}%p " +
              " ".join(f"{k}:{v[1]}" for k, v in sm["regime"].items()))


if __name__ == "__main__":
    main()
