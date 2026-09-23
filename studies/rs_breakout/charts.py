"""검증 보고서용 매수 시점 차트 (이벤트별 PNG).

구성: 위 = 일봉 캔들 + MA20/60/120 + 트리거 점선 + 후보 등록일 세로선 + 체결 ▲(갭 체결은 다른 색)
      + 20거래일 뒤 종가 ◆, 가운데 = 거래량, 아래 = RS 라인(선행 신고가 날짜에 점)
기간: 체결 전 before_days ~ 체결 후 after_days 거래일
표본: 시장·RS 구간마다 무작위 per_bin_random + 20일 수익률 최고 per_bin_best + 최악 per_bin_worst
      (좋은 사례만 고르지 않도록 무작위 표본은 최고·최악과 겹치지 않게 뽑는다)

전체는 output/rs_breakout/charts/에 두고, 구간·시장별 commit_per_bin 장만
studies/rs_breakout/figures/cases/로 복사해 커밋한다.
"""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd

from common import krx, us
from common.config import paths
from studies.rs_breakout.analyze import cfg, load

HERE = Path(__file__).resolve().parent
CASES = HERE / "figures" / "cases"

UP, DOWN = "#e34948", "#2a78d6"          # 국내 관례: 상승 빨강, 하락 파랑
MA_COLORS = {20: "#1baf7a", 60: "#eda100", 120: "#52514e"}
FILL, FILL_GAP, AFTER, INK2 = "#eb6834", "#4a3aa7", "#0b0b0b", "#52514e"


def select(e: pd.DataFrame, ch: dict) -> pd.DataFrame:
    rng = np.random.default_rng(ch["seed"])
    picks = []
    for b in e["rs_bin"].cat.categories:
        g = e[(e["rs_bin"] == b) & e["r20"].notna()]
        best = g.nlargest(ch["per_bin_best"], "r20")
        worst = g.nsmallest(ch["per_bin_worst"], "r20")
        rest = g.drop(best.index.union(worst.index))
        n = min(ch["per_bin_random"], len(rest))
        rand = rest.iloc[np.sort(rng.choice(len(rest), n, replace=False))] if n else rest.iloc[:0]
        for kind, df in (("random", rand), ("best", best), ("worst", worst)):
            df = df.assign(kind=kind, rank=range(1, len(df) + 1))
            picks.append(df)
    return pd.concat(picks)


def _frames(label: str):
    """차트용 (OHLCV 패널 dict, 지수 시리즈 선택 함수)."""
    if label == "kr":
        P = krx.panels()
        idx = krx.index_close().reindex(P["close"].index)
        vol = P["volume_raw"]
        return P, vol, lambda mkt: idx["KOSPI" if mkt == "KOSPI" else "KOSDAQ"]
    ev = cfg()["events"]
    prices = us.download([])
    prices = prices[prices["date"] <= pd.Timestamp(ev["us_end"])]
    U = us.panels(prices)
    dates = U["close"][us.INDEX_TICKER].dropna().index
    U = {k: v.reindex(dates) for k, v in U.items()}
    return U, U["volume"], lambda mkt: U["close"][us.INDEX_TICKER]


def draw(r: pd.Series, P: dict, vol: pd.DataFrame, index_for, ch: dict, path: Path, label: str):
    code = r["code"]
    close = P["close"][code]
    dates = close.index
    j = dates.get_loc(r["fill_date"])
    lo, hi = max(j - ch["before_days"], 0), min(j + ch["after_days"], len(dates) - 1)
    full = pd.DataFrame({"Open": P["open"][code], "High": P["high"][code], "Low": P["low"][code],
                         "Close": close, "Volume": vol[code].fillna(0)})
    mas = {n: close.rolling(n, min_periods=n).mean() for n in MA_COLORS}
    rs_line = close / index_for(r["market"])
    win = full.iloc[lo:hi + 1].copy()
    # 거래정지일은 시가·고가·저가가 NaN → 종가로 채워 캔들이 끊기지 않게 (표시용)
    for col in ("Open", "High", "Low"):
        win[col] = win[col].fillna(win["Close"])
    win = win.dropna(subset=["Close"])
    idx = win.index

    def marker(day, value):
        s = pd.Series(np.nan, index=idx)
        if day in s.index:
            s[day] = value
        return s

    ap = [mpf.make_addplot(mas[n].reindex(idx), color=c, width=1.0) for n, c in MA_COLORS.items()]
    ap.append(mpf.make_addplot(marker(r["fill_date"], r["fill_price"] * 0.97), type="scatter",
                               marker="^", markersize=90, color=FILL_GAP if r["gap"] == 1.0 else FILL))
    k20 = j + 20
    if k20 <= hi and dates[k20] in idx:
        ap.append(mpf.make_addplot(marker(dates[k20], close.iloc[k20]), type="scatter", marker="D",
                                   markersize=45, color=AFTER))
    rsl = rs_line.reindex(idx)
    ap.append(mpf.make_addplot(rsl, panel=2, color=DOWN, width=1.1, ylabel="RS 라인"))
    if pd.notna(r.get("rsl_lead_date")) and r["rsl_lead_date"] in idx:
        ap.append(mpf.make_addplot(marker(r["rsl_lead_date"], rsl[r["rsl_lead_date"]]), panel=2,
                                   type="scatter", marker="o", markersize=50, color=FILL))

    mc = mpf.make_marketcolors(up=UP, down=DOWN, edge="inherit", wick="inherit", volume="#b8b7b0")
    style = mpf.make_mpf_style(marketcolors=mc, gridcolor="#e6e5e0", gridstyle="-",
                               facecolor="#fcfcfb", figcolor="#fcfcfb",
                               rc={"font.family": ch["font"], "axes.unicode_minus": False,
                                   "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2,
                                   "xtick.color": INK2, "ytick.color": INK2})
    name = r["name"] if label == "kr" else code
    title = (f"{name} ({code})  체결 {r['fill_date']:%Y-%m-%d}  RS {r['rs']:.0f}  "
             f"20일 {r['r20'] * 100:+.1f}%  [{r['kind']}]")
    vlines = [d for d in (r["reg_date"],) if d in idx]
    fig, axes = mpf.plot(win, type="candle", style=style, addplot=ap, volume=True,
                         panel_ratios=(5, 1.3, 2), figsize=(11, 7.5), returnfig=True,
                         hlines=dict(hlines=[r["trigger"]], colors=[INK2], linestyle="--", linewidths=0.9),
                         vlines=dict(vlines=vlines, colors=["#9a998f"], linewidths=0.8, linestyle=":")
                         if vlines else None,
                         datetime_format="%y-%m", xrotation=0, tight_layout=True, ylabel="")
    axes[0].set_title(title, loc="left", fontsize=11, color="#0b0b0b")
    handles = [plt.Line2D([], [], color=c, lw=1.2, label=f"MA{n}") for n, c in MA_COLORS.items()]
    handles += [plt.Line2D([], [], color=INK2, ls="--", lw=0.9, label="트리거(등록일 52주 종가 고가)"),
                plt.Line2D([], [], color="#9a998f", ls=":", lw=0.9, label="후보 등록일"),
                plt.Line2D([], [], marker="^", ls="", color=FILL, label="체결"),
                plt.Line2D([], [], marker="^", ls="", color=FILL_GAP, label="갭 체결(시가)"),
                plt.Line2D([], [], marker="D", ls="", color=AFTER, label="20거래일 뒤 종가")]
    axes[0].legend(handles=handles, loc="upper left", fontsize=7.5, frameon=False, ncol=4)
    rs_ax = axes[4] if len(axes) > 4 else axes[-2]
    if pd.notna(r.get("rsl_lead_date")):
        rs_ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=FILL,
                                         label="RS 라인 선행 신고가")], loc="upper left", fontsize=7.5,
                     frameon=False)
    fig.savefig(path, dpi=100, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    c = cfg()
    ch = c["charts"]
    out_root = paths()["output_dir"] / "rs_breakout" / "charts"
    if CASES.exists():
        shutil.rmtree(CASES)
    CASES.mkdir(parents=True)
    listing = []
    for label in ("kr", "us"):
        e = load(label, c)
        sel = select(e, ch)
        P, vol, index_for = _frames(label)
        od = out_root / label
        od.mkdir(parents=True, exist_ok=True)
        for f in od.glob("*.png"):
            f.unlink()
        for _, r in sel.iterrows():
            b = str(r["rs_bin"]).replace(">=", "ge").replace("<", "lt")
            fn = f"{label}_rs{b}_{r['kind']}{r['rank']:02d}_{r['fill_date']:%Y%m%d}_{r['code']}.png"
            draw(r, P, vol, index_for, ch, od / fn, label)
            keep = r["rank"] <= ch["commit_per_bin"][r["kind"]]
            if keep:
                shutil.copy(od / fn, CASES / fn)
            listing.append({"market": label, "rs_bin": r["rs_bin"], "kind": r["kind"], "rank": r["rank"],
                            "code": r["code"], "name": r["name"], "fill_date": r["fill_date"].date(),
                            "rs": r["rs"], "r20": r["r20"], "gap": r["gap"], "file": fn,
                            "committed": keep})
        print(f"{label}: 차트 {len(sel)}장 → {od}")
    lst = pd.DataFrame(listing)
    lst.to_csv(out_root / "chart_index.csv", index=False, encoding="utf-8-sig")
    lst[lst["committed"]].to_csv(HERE / "results" / "chart_cases.csv", index=False, encoding="utf-8-sig")
    print(f"전체 {len(lst)}장, 커밋 대상 {int(lst['committed'].sum())}장")


if __name__ == "__main__":
    main()
