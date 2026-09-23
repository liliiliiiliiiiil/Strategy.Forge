"""재현 검증: Stock-Scanner/results/의 실제 발송 CSV vs 같은 날짜로 재현한 후보 목록.

국장은 두 로직으로 각각 재현한다.
  old: 검증 구간(07-11~08-18)에 실제로 돌던 로직 (거래량 순위 → 거래대금 상위 50)
  new: 현재 로직이자 본 분석 로직 (시총 상위 300 → 거래대금 상위 50)
미장도 두 유니버스로 재현한다.
  old: 현재 S&P500 ∪ 폴백 NASDAQ100 목록 (검증 구간에 실제로 쓰인 조합)
  new: 현재 S&P500 ∪ 현재 NASDAQ100 (본 분석 유니버스)

출력: output/rs_breakout/validation_*.csv, studies/rs_breakout/validation.md
"""
from pathlib import Path

import pandas as pd

from common import krx, us
from common.config import load_yaml, paths
from studies.rs_breakout import scanner as sc

HERE = Path(__file__).resolve().parent


def cfg() -> dict:
    return load_yaml(HERE / "config.yaml")


def out_dir() -> Path:
    d = paths()["output_dir"] / "rs_breakout"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_actual(prefix: str, trade_days: pd.DatetimeIndex, start, end) -> pd.DataFrame:
    """results/{prefix}_YYYYMMDD.csv → (trade_date, key, ratio_pct, tv_rank). 파일 날짜 이하
    마지막 거래일을 그 목록의 데이터 날짜로 본다 (토요일 수동 실행 = 금요일 데이터)."""
    res = paths()["stock_scanner"] / "results"
    rows, picked = [], {}
    for f in sorted(res.glob(f"{prefix}_*.csv")):
        fdate = pd.Timestamp(f.stem.split("_")[1])
        # 파일 날짜 자체가 검증 구간 밖이면 버린다 (데이터 끝 이후 파일이 마지막 날로 몰리지 않게)
        if fdate > pd.Timestamp(end) or fdate < pd.Timestamp(start):
            continue
        td = trade_days[trade_days <= fdate]
        if td.empty:
            continue
        picked[td[-1]] = f   # 같은 거래일로 매핑되는 파일(휴일 실행)은 마지막 파일을 쓴다
    for tdate, f in sorted(picked.items()):
        enc = "utf-8-sig" if prefix == "kr" else "utf-8"
        df = pd.read_csv(f, encoding=enc, dtype=str)
        key = "종목코드" if prefix == "kr" else "티커"
        for _, r in df.iterrows():
            k = r[key].strip()
            rows.append({"file": f.name, "date": tdate,
                         "key": k.zfill(6) if prefix == "kr" else k,
                         "name": r.get("종목명", k),
                         "ratio_pct": float(r["고가대비(%)"]),
                         "tv_rank": int(float(r["거래대금순위"]))})
    return pd.DataFrame(rows)


def compare(actual: pd.DataFrame, cand: pd.DataFrame, uni: pd.DataFrame, met: dict,
            cfgs: dict, label: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """날짜별 일치율 + 실제 종목별 진단 + 요약."""
    per_date, diag = [], []
    for d, g in actual.groupby("date"):
        act = set(g["key"])
        rep = set(cand.columns[cand.loc[d].fillna(False).to_numpy(bool)]) if d in cand.index else set()
        per_date.append({"logic": label, "date": d.date(), "actual": len(act), "repro": len(rep),
                         "common": len(act & rep), "only_actual": ", ".join(sorted(act - rep)),
                         "only_repro": ", ".join(sorted(rep - act))})
        for _, r in g.iterrows():
            k = r["key"]
            has = k in met["ratio"].columns and d in met["ratio"].index
            ratio = met["ratio"].at[d, k] * 100 if has else float("nan")
            in_uni = bool(has and pd.notna(uni.at[d, k])) if k in uni.columns else False
            rows_ = met["rows"].at[d, k] if has else float("nan")
            in_rng = cfgs["high_52w_min_ratio"] * 100 <= ratio <= cfgs["high_52w_max_ratio"] * 100
            trend = bool(met["uptrend"].at[d, k]) if has else False
            if not has or pd.isna(ratio):
                reason = "데이터 없음"
            elif k in rep:
                reason = "일치"
            elif not in_uni:
                reason = "유니버스 밖"
            elif not in_rng:
                reason = "비율 범위 밖"
            elif rows_ >= cfgs["min_data_days"] and not trend:
                reason = "정배열 불일치"
            else:
                reason = "기타"
            diag.append({"logic": label, "date": d.date(), "key": k, "name": r["name"],
                         "actual_ratio": r["ratio_pct"], "repro_ratio": round(ratio, 2),
                         "diff_pctp": round(ratio - r["ratio_pct"], 3),
                         "actual_tv_rank": r["tv_rank"],
                         "repro_tv_rank": uni.at[d, k] if in_uni else None,
                         "reason": reason})
    pdf, ddf = pd.DataFrame(per_date), pd.DataFrame(diag)
    a, rp, c = pdf["actual"].sum(), pdf["repro"].sum(), pdf["common"].sum()
    in_u = ddf[ddf["reason"].isin(["일치", "비율 범위 밖", "정배열 불일치", "기타"])]
    summary = {
        "logic": label, "days": len(pdf), "actual": int(a), "repro": int(rp), "common": int(c),
        "recall": c / a if a else float("nan"), "precision": c / rp if rp else float("nan"),
        "ratio_absdiff_median": ddf["diff_pctp"].abs().median(),
        "ratio_absdiff_p90": ddf["diff_pctp"].abs().quantile(0.9),
        "in_universe": len(in_u),
        "cond_agreement": (in_u["reason"] == "일치").mean() if len(in_u) else float("nan"),
        "reasons": ddf["reason"].value_counts().to_dict(),
    }
    return pdf, ddf, summary


def estimate_old_pool(actual: pd.DataFrame, P: dict, market: pd.DataFrame, codes) -> pd.DataFrame:
    """진단용: 옛 로직의 실제 거래량 풀 크기 N을 역추정한다. 날짜·시장마다 '거래량 상위 N 안에서
    거래대금 순위'가 실제 CSV의 거래대금순위와 가장 가깝게 되는 N을 찾는다. 결과는 설명에만 쓰고
    재현 로직(config의 old_volume_pool)은 바꾸지 않는다."""
    grid = list(range(50, 300, 5)) + list(range(300, 2000, 25))
    out = []
    for m in ("KOSPI", "KOSDAQ"):
        for d, g in actual.groupby("date"):
            inm = (market.loc[d] == m)
            g = g[g["key"].isin(inm.index[inm.fillna(False).to_numpy(bool)])]
            if g.empty:
                continue
            cols = inm.index[inm.fillna(False).to_numpy(bool)]
            order = P["volume_raw"].loc[d, cols].sort_values(ascending=False).index
            val = P["value"].loc[d, cols]
            best = min((sum(abs(val[order[:n]].rank(ascending=False, method="first").get(k, 999) - t)
                            for k, t in zip(g["key"], g["tv_rank"])), n) for n in grid)
            out.append({"market": m, "date": d.date(), "n_actual": len(g), "best_pool": best[1],
                        "abs_rank_err": best[0]})
    return pd.DataFrame(out)


def run_kr(c: dict):
    s = c["scanner"]
    P = krx.panels()
    close = P["close"]
    names = krx.names()
    codes = sc.non_etf_codes(close.columns, names)
    market = krx.market_panel(close.index, codes)
    P = {k: v[codes] for k, v in P.items()}
    met = sc.kr_metrics(P["close"], s)
    v = c["validate"]
    win = close.index[(close.index >= v["start"]) & (close.index <= v["end"])]
    met = {k: x.loc[win] for k, x in met.items()}
    actual = read_actual("kr", close.index, v["start"], v["end"])
    actual["name"] = actual["name"].fillna(actual["key"])
    results = []
    for label, fn in (("KR-old", sc.kr_universe_old), ("KR-new", sc.kr_universe_new)):
        uni = fn({k: x.loc[win] for k, x in P.items()}, market.loc[win], s)
        cand = sc.candidates(uni, met, s)
        results.append(compare(actual, cand, uni, met, s, label))
    pool = estimate_old_pool(actual, {k: x.loc[win] for k, x in P.items()}, market.loc[win], codes)
    pool.to_csv(out_dir() / "validation_old_pool_estimate.csv", index=False)
    print(pool.groupby("market")["best_pool"].describe().to_string())
    return results


def run_us(c: dict):
    s, v = c["scanner"], c["validate"]
    prices = us.download([])  # 캐시 사용
    U = us.panels(prices)
    idx_days = U["close"]["^GSPC"].dropna().index
    cons = us.current_constituents()
    sp = cons.loc[cons["index"] == "SP500", "ticker"].tolist()
    ndx = cons.loc[cons["index"] == "NDX", "ticker"].tolist()
    close = U["close"].drop(columns=["^GSPC"])
    met = sc.us_metrics(close, s)
    win = idx_days[(idx_days >= v["start"]) & (idx_days <= v["end"])]
    met = {k: x.loc[win] for k, x in met.items()}
    actual = read_actual("us", idx_days, v["start"], v["end"])
    results = []
    for label, tick in (("US-old", sorted(set(sp) | set(sc.NASDAQ100_CORE_OLD))),
                        ("US-new", sorted(set(sp) | set(ndx)))):
        uni = sc.us_universe(U["close_raw"].loc[win], U["volume"].loc[win], tick, s)
        uni = uni.reindex(columns=close.columns)
        cand = sc.candidates(uni, met, s)
        results.append(compare(actual, cand, uni, met, s, label))
    return results


def _fmt(x, pct=False):
    if pd.isna(x):
        return "-"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def main():
    c = cfg()
    res = run_kr(c) + run_us(c)
    od = out_dir()
    pd.concat([r[0] for r in res]).to_csv(od / "validation_by_date.csv", index=False, encoding="utf-8-sig")
    pd.concat([r[1] for r in res]).to_csv(od / "validation_actual_rows.csv", index=False, encoding="utf-8-sig")
    lines = ["| 로직 | 일수 | 실제 | 재현 | 공통 | 재현율(recall) | 정밀도(precision) | 고가대비 오차 중앙값(%p) | 오차 90분위(%p) | 같은 유니버스 조건 일치 | 실제 종목 분류 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, _, sm in res:
        reasons = ", ".join(f"{k} {v}" for k, v in sm["reasons"].items())
        lines.append(f"| {sm['logic']} | {sm['days']} | {sm['actual']} | {sm['repro']} | {sm['common']} | "
                     f"{_fmt(sm['recall'], True)} | {_fmt(sm['precision'], True)} | "
                     f"{_fmt(sm['ratio_absdiff_median'])} | {_fmt(sm['ratio_absdiff_p90'])} | "
                     f"{_fmt(sm['cond_agreement'], True)} ({sm['in_universe']}건) | {reasons} |")
    rows = pd.concat([r[1] for r in res])
    edge = rows[(rows["logic"] == "US-old") & (rows["reason"] == "유니버스 밖")]
    if len(edge):
        lines += ["", f"US-old '유니버스 밖' {len(edge)}건의 실제 거래대금순위: "
                      f"{int(edge['actual_tv_rank'].min())}~{int(edge['actual_tv_rank'].max())}위"]
    table = "\n".join(lines)
    (od / "validation_summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
