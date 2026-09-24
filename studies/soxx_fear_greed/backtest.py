"""SOXX Fear & Greed 백테스트 (6개 지표, Put/Call 제외).

판정 기준은 docs/criteria.md (결과 전 확정). 이 스크립트는 표·판정·차트를 만들고,
해석은 docs/results.md에 사람이 정리한다.

출력(커밋): docs/tables.md, docs/figures/score_vs_soxx.png
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from studies.soxx_fear_greed.indicators import (
    HERE, INDICATORS, LABELS, composite, fetch_closes, label, parse_holdings, raw_indicators, rolling_percentile,
)

HOLDINGS = HERE / "holdings_2026-09-22.csv"
DOCS = HERE / "docs"
HORIZONS = [20, 60]
SUBPERIODS = [("2008~2016", None, "2016-12-31"), ("2017~현재", "2017-01-01", None)]
BUCKETS = [name for _, _, name in LABELS]
EXTREMES = {"극단적 공포": 1, "극단적 탐욕": -1}  # 역발상 가설의 기대 방향 (+1: 무조건부보다 높음)
NAMES_KR = {"momentum": "Momentum", "strength": "Strength", "breadth": "Breadth",
            "volatility": "Volatility", "safe_haven": "Safe Haven", "junk_bond": "Junk Bond"}


def last_completed_session(idx: pd.DatetimeIndex) -> pd.Timestamp:
    """장중에 돌리면 오늘 봉은 미완성 → 제외."""
    now = datetime.now(ZoneInfo("America/New_York"))
    if idx[-1].date() == now.date() and (now.hour, now.minute) < (16, 15):
        return idx[-2]
    return idx[-1]


def bucket_stats(df: pd.DataFrame, h: int) -> pd.DataFrame:
    col = f"fwd{h}"
    d = df.dropna(subset=[col])
    rows = {}
    for b in BUCKETS + ["무조건부"]:
        r = d[col] if b == "무조건부" else d.loc[d["label"] == b, col]
        rows[b] = {"n": len(r), "mean": r.mean(), "median": r.median(), "win": (r > 0).mean()}
    return pd.DataFrame(rows).T


def direction(by_h: dict, bucket: str) -> tuple[int, dict]:
    """20·60일 평균·중앙값 4개가 모두 무조건부보다 높으면 +1, 모두 낮으면 -1, 섞이면 0.
    by_h: 기간(h)별 표본 (비중첩은 h마다 추출 간격이 다름)."""
    signs = {}
    for h in HORIZONS:
        st = bucket_stats(by_h[h], h)
        if st.loc[bucket, "n"] == 0:
            return 0, {}
        for k in ["mean", "median"]:
            signs[f"{k}{h}"] = 1 if st.loc[bucket, k] > st.loc["무조건부", k] else -1
    v = set(signs.values())
    return (v.pop() if len(v) == 1 else 0), signs


def nonoverlap(df: pd.DataFrame, h: int) -> pd.DataFrame:
    return df.iloc[::h]


def subperiod(df: pd.DataFrame, lo, hi) -> pd.DataFrame:
    return df.loc[lo:hi]


def fmt_pct(x) -> str:
    return "" if pd.isna(x) else f"{x * 100:+.2f}%"


def stats_md(st: pd.DataFrame) -> str:
    lines = ["| 구간 | n | 평균 | 중앙값 | 승률 |", "| --- | ---: | ---: | ---: | ---: |"]
    for b, r in st.iterrows():
        lines.append(f"| {b} | {int(r['n'])} | {fmt_pct(r['mean'])} | {fmt_pct(r['median'])} | "
                     f"{'' if pd.isna(r['win']) else f'{r['win'] * 100:.1f}%'} |")
    return "\n".join(lines)


def chart(df: pd.DataFrame, path):
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    fear, greed, neutral = "#d6452f", "#2a78d6", "#f0efec"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    fig.patch.set_facecolor("#fcfcfb")
    for ax in (ax1, ax2):
        ax.set_facecolor("#fcfcfb")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted, labelsize=9)
        ax.grid(axis="y", color=grid, lw=0.6)

    ax1.plot(df.index, df["close"], color=greed, lw=1.2)
    ax1.set_yscale("log")
    ax1.set_title("SOXX 종가 (수정주가, 로그 축)", loc="left", fontsize=11, color=ink)

    bands = [(0, 24.5, fear, 0.22), (24.5, 44.5, fear, 0.10), (44.5, 55.5, neutral, 1.0),
             (55.5, 75.5, greed, 0.10), (75.5, 100, greed, 0.22)]
    for lo, hi, c, a in bands:
        ax2.axhspan(lo, hi, color=c, alpha=a, lw=0)
    ax2.plot(df.index, df["score"], color=ink, lw=0.7)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 25, 45, 56, 76, 100])
    ax2.set_title("합성 점수 (6개 지표, 0 공포 ~ 100 탐욕)", loc="left", fontsize=11, color=ink)
    for (lo, hi, name), y in zip(LABELS, [12, 35, 50, 66, 88]):
        ax2.text(1.005, y / 100, name, transform=ax2.transAxes, fontsize=8, color=muted, va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    members = parse_holdings(HOLDINGS.read_text(encoding="utf-8"))
    px = fetch_closes(["SOXX", "TLT", "HYG", "IEF", "SPY"] + members)
    raw, denom = raw_indicators(px, members)
    pct = composite(raw)

    start = pct.index[(pct["n_used"] == len(INDICATORS)).argmax()]
    end = last_completed_session(pct.index)
    soxx = px["SOXX"].reindex(pct.index)
    df = pct.loc[start:end].copy()
    df["label"] = df["score"].map(label)
    df["close"] = soxx.loc[start:end]
    for h in HORIZONS:
        df[f"fwd{h}"] = (soxx.shift(-h) / soxx - 1).loc[start:end]

    out = [f"# 자동 생성 표 (backtest.py)\n",
           f"- 기간: {start.date()} ~ {end.date()} ({len(df)}거래일), 구성종목 {len(members)}개 (holdings 2026-09-22 스냅샷)",
           f"- 6개 지표가 모두 준비된 첫날부터. 이후 지표 누락일: {(df['n_used'] < len(INDICATORS)).sum()}일"]

    # 분모 종목 수
    dn = denom.loc[start:end]
    out.append("\n## Strength/Breadth 분모 종목 수\n")
    out.append("| 지표 | 최소 | 최소 날짜 | 최대 |\n| --- | ---: | --- | ---: |")
    for c, name in [("strength_n", "Strength (252일 이력)"), ("breadth_n", "Breadth (50일 이력)")]:
        out.append(f"| {name} | {dn[c].min()} | {dn[c].idxmin().date()} | {dn[c].max()} |")

    # 상관행렬
    cm = df[INDICATORS].corr().rename(index=NAMES_KR, columns=NAMES_KR)
    out.append("\n## a. 지표 간 상관 (백분위 점수, Pearson)\n")
    out.append("| | " + " | ".join(cm.columns) + " |\n|---|" + "---:|" * len(cm.columns))
    for i, r in cm.iterrows():
        out.append(f"| {i} | " + " | ".join(f"{v:.2f}" for v in r) + " |")
    alt = rolling_percentile((soxx.pct_change(20, fill_method=None)
                              - px["SPY"].reindex(pct.index).pct_change(20, fill_method=None)).dropna())
    alt = alt.reindex(df.index)
    out.append("\n비교용 (합성 미포함) — SOXX−SPY 20일 수익률 백분위와 각 지표의 상관:\n")
    out.append("| | " + " | ".join(NAMES_KR.values()) + " |\n|---|" + "---:|" * len(INDICATORS))
    out.append("| SOXX−SPY | " + " | ".join(f"{alt.corr(df[c]):.2f}" for c in INDICATORS) + " |")

    # 구간 분포
    out.append("\n## 구간별 일수\n")
    out.append("| 구간 | 일수 | 비율 |\n| --- | ---: | ---: |")
    vc = df["label"].value_counts()
    for b in BUCKETS:
        out.append(f"| {b} | {vc.get(b, 0)} | {vc.get(b, 0) / len(df) * 100:.1f}% |")

    # b. 이후 수익률
    samples = {"전체 (중첩)": {h: df for h in HORIZONS},
               "비중첩": {h: nonoverlap(df, h) for h in HORIZONS}}
    for name, lo, hi in SUBPERIODS:
        samples[name] = {h: subperiod(df, lo, hi) for h in HORIZONS}
        samples[f"{name} 비중첩"] = {h: nonoverlap(subperiod(df, lo, hi), h) for h in HORIZONS}
    out.append("\n## b. 구간별 이후 SOXX 수익률 (종가 t → t+N)\n")
    out.append("중첩 표본은 선행 수익률 구간이 겹쳐 독립이 아니다. 비중첩은 첫날부터 N일 간격 추출.")
    for name, by_h in samples.items():
        for h in HORIZONS:
            out.append(f"\n### {name} — {h}일\n")
            out.append(stats_md(bucket_stats(by_h[h], h)))

    # 표본 수 요약
    out.append("\n## 극단 구간 표본 수\n")
    cols = list(samples)
    out.append("| 구간 | 기간 | " + " | ".join(cols) + " |\n| --- | --- |" + " ---: |" * len(cols))
    for b in EXTREMES:
        for h in HORIZONS:
            ns = [int(bucket_stats(samples[c][h], h).loc[b, "n"]) for c in cols]
            out.append(f"| {b} | {h}일 | " + " | ".join(map(str, ns)) + " |")

    # 판정
    out.append("\n## 판정 (docs/criteria.md)\n")
    out.append("부호: 20일 평균·중앙값, 60일 평균·중앙값이 무조건부보다 높으면 +, 낮으면 −. "
               "각 표본의 무조건부는 같은 표본 안에서 계산.\n")
    out.append("| 구간 | 기대 | 1 전체 | 2 비중첩 | 3a 2008~2016 | 3b 2017~현재 | 60일 비중첩 n | 결과 |")
    out.append("| --- | --- | --- | --- | --- | --- | ---: | --- |")
    verdicts = {}
    for b, want in EXTREMES.items():
        tests = {k: direction(samples[c], b) for k, c in
                 [("1", "전체 (중첩)"), ("2", "비중첩"), ("3a", SUBPERIODS[0][0]), ("3b", SUBPERIODS[1][0])]}
        n60 = int(bucket_stats(nonoverlap(df, 60), 60).loc[b, "n"])
        dirs = [t[0] for t in tests.values()]
        if n60 < 10:
            v = "판정 불가 (60일 비중첩 n<10)"
        elif all(d == want for d in dirs):
            v = "통과"
        elif all(d == -want for d in dirs):
            v = "추세 지표 성격"
        else:
            v = "불통과"
        verdicts[b] = v
        cell = lambda t: {1: "+", -1: "−", 0: "혼재"}[t[0]] + " (" + " ".join(
            f"{k}{'+' if s > 0 else '−'}" for k, s in t[1].items()) + ")"
        out.append(f"| {b} | {'+' if want > 0 else '−'} | " + " | ".join(cell(t) for t in tests.values())
                   + f" | {n60} | {v} |")
    overall = "통과" if "통과" in verdicts.values() else "검증 실패"
    out.append(f"\n**종합: {overall}**")

    (DOCS / "figures").mkdir(parents=True, exist_ok=True)
    chart(df, DOCS / "figures" / "score_vs_soxx.png")
    (DOCS / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    out_dir = HERE.parents[1] / "output" / "soxx_fear_greed"  # 커밋 안 함
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "daily.csv", float_format="%.4f")
    print("\n".join(out))


if __name__ == "__main__":
    main()
