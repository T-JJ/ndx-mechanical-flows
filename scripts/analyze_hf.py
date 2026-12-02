"""高频数据分析 → docs/data/hf.json（网页“高频资金流”页签）
输入：rotation.sqlite 的 hf_* 表（build_hf_db.py 生成）+ docs/data/seasonality.json（13F 季度结论，用于交叉验证）
分析：
  1 日历月季节性：纳指涨跌/波动 + 各类资金（被动纳指基金、杠杆 ETF、期货资产管理人/杠杆基金、ICI 主动共同基金与股票 ETF）
  2 主动 vs 被动：ICI 美国股票型共同基金（≈主动）与股票型 ETF（≈被动）月度净流量
  3 领先滞后：资金流与纳指涨跌在不同滞后期的相关
  4 杠杆 ETF 逆势：周度净申赎 vs 当周涨跌
  5 期货持仓：资产管理人、杠杆基金净多头占比的长期走势与阶段
  6 调仓日事件研究：季度调仓、12 月年度重构、季末、普通期权到期（对照）前后 5 日成交额、涨跌、VXN
  7 阶段对比表
  8 资金流与波动
"""
import os, sys, json, re, sqlite3, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import PROC, DOCS

DB = os.path.join(PROC, "rotation.sqlite")
OUTJ = os.path.join(DOCS, "data", "hf.json")
MONTHS = list(range(1, 13))
PHASES = [("2010–2014 宽松牛市", "2010-01-01", "2014-12-31"), ("2015–2019 震荡上行", "2015-01-01", "2019-12-31"),
          ("2020–2021 疫情放水", "2020-01-01", "2021-12-31"), ("2022 加息熊市", "2022-01-01", "2022-12-31"),
          ("2023– AI 行情", "2023-01-01", "2099-12-31")]


def tstat(x):
    x = pd.Series(x).dropna()
    if len(x) < 3 or x.std() == 0: return None
    return float(x.mean() / (x.std() / math.sqrt(len(x))))


def r2(x, d=4):
    if x is None: return None
    try:
        if isinstance(x, (float, np.floating)) and (np.isnan(x) or np.isinf(x)): return None
    except Exception: pass
    return round(float(x), d)


def corr(a, b):
    j = pd.concat([a, b], axis=1, sort=True).dropna()
    if len(j) < 8: return None, len(j)
    return float(j.iloc[:, 0].corr(j.iloc[:, 1])), len(j)


def load():
    con = sqlite3.connect(DB)
    T = {n: pd.read_sql(f"select * from {n}", con) for n in
         ["hf_cftc", "hf_lev_etf_daily", "hf_ici", "hf_fund_monthly_flow", "hf_market_daily", "hf_events"]}
    con.close()
    return T


def main():
    T = load()
    mk = T["hf_market_daily"].copy(); mk["date"] = pd.to_datetime(mk.date); mk = mk.set_index("date").sort_index()
    out = {"generated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")}

    # ---------- 月度纳指
    mclose = mk.ndx_close.resample("ME").last()
    mret = mclose.pct_change()
    first_full = mk.index.min() + pd.offsets.MonthEnd(1)
    mret = mret[mret.index > first_full]
    mvol = mk.ndx_ret.groupby(pd.Grouper(freq="ME")).std() * math.sqrt(252)
    mvol = mvol[mvol.index > first_full]
    last_month_complete = mk.index.max() >= (mk.index.max() + pd.offsets.MonthEnd(0) - pd.Timedelta(days=3))
    if not last_month_complete:  # 当月未完，不进季节性
        mret = mret.iloc[:-1]; mvol = mvol.iloc[:-1]

    # ---------- 被动纳指基金（N-PORT 月度申赎，美元加权）
    f = T["hf_fund_monthly_flow"].copy()
    f = f[~f.flag.fillna("").str.startswith("季度") & f.net_flow.notna() & (f.net_assets_prev_q > 0)]
    pf = f.groupby("month_end").agg(flow=("net_flow", "sum"), base=("net_assets_prev_q", "sum"), n=("ticker", "nunique"))
    pf.index = pd.to_datetime(pf.index); pf["pct"] = pf.flow / pf.base
    # 只保留 QQQ 有数据的月份（QQQ 占这组基金规模的 80% 以上，没有 QQQ 的月份不可比）
    has_qqq = set(pd.to_datetime(f[f.ticker == "QQQ"].month_end))
    pf = pf[pf.index.isin(has_qqq)]

    # ---------- 杠杆 ETF（日 → 周/月），按纳指敞口：多头 3x/2x，空头 −3x/−2x/−1x
    lv = T["hf_lev_etf_daily"].copy(); lv["date"] = pd.to_datetime(lv.date)
    lv["exp_aum"] = lv.aum * lv.leverage.abs()
    lvd = lv.groupby("date").agg(flow=("flow_ndx_exposure", "sum"))
    expo = lv.pivot_table(index="date", columns="ticker", values="exp_aum").ffill().sum(axis=1)
    lvd["base"] = expo.shift(1); lvd["pct"] = lvd.flow / lvd.base
    lvd = lvd[lvd.index >= "2012-01-01"]  # 2010–2011 规模太小、单日噪声大
    lvd = lvd.join(mk.ndx_ret)
    lvm = lvd.resample("ME").agg({"flow": "sum", "pct": "sum"})
    lvw = lvd.resample("W-FRI").agg({"flow": "sum", "pct": "sum", "ndx_ret": lambda x: (1 + x).prod() - 1 if len(x) else np.nan})
    if not last_month_complete: lvm = lvm.iloc[:-1]

    # ---------- CFTC（周，周二持仓）
    c = T["hf_cftc"].copy(); c["report_date"] = pd.to_datetime(c.report_date); c = c.set_index("report_date").sort_index()
    pxw = mk.ndx_close.reindex(c.index, method="ffill")
    c["ret"] = pxw.pct_change()
    # 换仓力度：净多头合约数的变化 ÷ 过去 52 周平均总持仓。不用“占当周总持仓”的变化：
    # 总持仓在 3/6/9/12 月合约到期后会下降约 10%，占比会机械性上升，造成假的“季末加仓”
    c["oi52"] = c.oi.rolling(52, min_periods=20).mean().shift(1)
    for g in ["am", "lev", "dealer"]:
        c[g + "_chg"] = c[g + "_net"].diff() / c.oi52
        c.loc[c.is_roll_week == 1, g + "_chg"] = np.nan  # 换月周剔除
    cm_net = c[["am_net", "lev_net"]].resample("ME").last()
    cm_den = c.oi52.resample("ME").last().shift(1)
    cm_chg = pd.DataFrame({"am_net_pct_oi": cm_net.am_net.diff() / cm_den, "lev_net_pct_oi": cm_net.lev_net.diff() / cm_den})
    # ---------- ICI（月度，剔除重分类标记）
    ici = T["hf_ici"].copy(); ici = ici[ici.flag.fillna("") == ""]
    im = ici[(ici.freq == "M")].pivot_table(index="date", columns=["series", "category"], values="value_musd")
    im.index = pd.to_datetime(im.index)
    ici_flags = T["hf_ici"][(T["hf_ici"].flag.fillna("") != "") & T["hf_ici"].category.isin(["equity_domestic"])][["date", "freq", "series", "value_musd"]]

    # ============ 1 日历月季节性热力表
    def by_month(s, scale=1.0, kind="mean"):
        # t 值检验“这个月和全年平均有没有差别”：(该月均值 − 全部月份均值) ÷ 该月标准误
        s = s.dropna(); g = s.groupby(s.index.month); mu = s.mean()
        vals = [r2(g.get_group(m).mean() * scale, 4) if m in g.groups else None for m in MONTHS]
        ts = [r2(tstat(g.get_group(m) - mu), 2) if m in g.groups else None for m in MONTHS]
        ns = [int(len(g.get_group(m))) if m in g.groups else 0 for m in MONTHS]
        return {"values": vals, "t": ts, "n": ns, "start": s.index.min().strftime("%Y-%m"), "end": s.index.max().strftime("%Y-%m")}
    up = mret.groupby(mret.index.month).apply(lambda x: (x > 0).mean())
    rows = [
        dict(key="ndx_ret", name="纳指100 月涨跌（平均）", unit="pct", group="行情", **by_month(mret)),
        dict(key="ndx_vol", name="纳指100 月内波动（年化）", unit="pct", group="行情", **by_month(mvol)),
        dict(key="passive_nport", name="被动纳指基金 净申购（占规模）", unit="pct", group="被动", **by_month(pf.pct)),
        dict(key="ici_etf", name="美国股票 ETF 净流入（亿美元）", unit="yi", group="被动", **by_month(im.get(("etf", "equity_domestic"), pd.Series(dtype=float)) / 100)),
        dict(key="ici_mf", name="美国股票共同基金 净流入（亿美元）", unit="yi", group="主动", **by_month(im.get(("mf", "equity_domestic"), pd.Series(dtype=float)) / 100)),
        dict(key="cftc_am", name="期货·资产管理人 净多头变化（占持仓）", unit="pp", group="机构", **by_month(cm_chg.am_net_pct_oi)),
        dict(key="cftc_lev", name="期货·杠杆基金 净多头变化（占持仓）", unit="pp", group="对冲", **by_month(cm_chg.lev_net_pct_oi)),
        dict(key="lev_etf", name="杠杆/反向 ETF 净申赎（占纳指敞口）", unit="pct", group="散户", **by_month(lvm.pct)),
    ]
    prof = pd.DataFrame({r["key"]: r["values"] for r in rows}, index=MONTHS).astype(float)
    out["season"] = {"months": [f"{m}月" for m in MONTHS], "rows": rows, "ndx_up_rate": [r2(up.get(m), 3) for m in MONTHS],
                     "profile_corr_with_ndx": {k: r2(prof[k].corr(prof["ndx_ret"]), 2) for k in prof.columns if k != "ndx_ret"}}

    # ============ 2 主动 vs 被动（ICI 月度）
    raw = T["hf_ici"]; rm = raw[(raw.freq == "M") & (raw.category == "equity_domestic") & raw.series.isin(["mf", "etf"])]
    ap = rm.pivot_table(index="date", columns="series", values="value_musd").sort_index()
    fl = rm[rm.flag.fillna("") != ""].assign(k=lambda x: x.date + "|" + x.series)
    out["ici_monthly"] = {"dates": [d[:7] for d in ap.index],
                          "mf": [r2(v / 100, 1) for v in ap.get("mf", pd.Series(index=ap.index)).values],
                          "etf": [r2(v / 100, 1) for v in ap.get("etf", pd.Series(index=ap.index)).values],
                          "flagged": sorted(set(fl.date.str[:7]))}
    rw = raw[(raw.freq == "W") & (raw.category == "equity_domestic") & raw.series.isin(["mf", "etf"])]
    apw = rw.pivot_table(index="date", columns="series", values="value_musd").sort_index()
    flw = sorted(set(rw[rw.flag.fillna("") != ""].date))
    out["ici_weekly"] = {"dates": list(apw.index), "mf": [r2(v / 100, 1) for v in apw.get("mf", pd.Series(index=apw.index)).values],
                         "etf": [r2(v / 100, 1) for v in apw.get("etf", pd.Series(index=apw.index)).values], "flagged": flw}
    # ICI 统计：每年 10、12 月共同基金流出占全年
    mfm = im.get(("mf", "equity_domestic"), pd.Series(dtype=float)).dropna()
    etfm = im.get(("etf", "equity_domestic"), pd.Series(dtype=float)).dropna()
    def top_months(s, k=3, asc=True):
        g = s.groupby(s.index.month).mean().sort_values(ascending=asc)
        return [int(m) for m in g.index[:k]]
    ici_stat = {"mf_worst_months": top_months(mfm, 3, True), "etf_best_months": top_months(etfm, 3, False),
                "mf_mean": r2(mfm.mean() / 100, 0), "etf_mean": r2(etfm.mean() / 100, 0),
                "n_months": int(len(mfm)), "start": mfm.index.min().strftime("%Y-%m") if len(mfm) else None,
                "end": mfm.index.max().strftime("%Y-%m") if len(mfm) else None,
                "mf_neg_share": r2((mfm < 0).mean(), 3)}
    q4 = mfm[mfm.index.month.isin([10, 12])]; rest = mfm[~mfm.index.month.isin([10, 12])]
    ici_stat["mf_oct_dec_mean"] = r2(q4.mean() / 100, 0); ici_stat["mf_other_mean"] = r2(rest.mean() / 100, 0)
    e4 = etfm[etfm.index.month.isin([11, 12])]; erest = etfm[~etfm.index.month.isin([11, 12])]
    ici_stat["etf_nov_dec_mean"] = r2(e4.mean() / 100, 0); ici_stat["etf_other_mean"] = r2(erest.mean() / 100, 0)
    out["ici_stat"] = ici_stat

    # ============ 3 被动纳指基金月度 + 纳指月涨跌
    pfx = pf.join(mret.rename("ndx_ret"), how="left")
    out["passive_monthly"] = {"dates": [d.strftime("%Y-%m") for d in pfx.index], "flow_yi": [r2(v / 1e8, 1) for v in pfx.flow],
                              "pct": [r2(v, 5) for v in pfx.pct], "ndx_ret": [r2(v, 4) for v in pfx.ndx_ret],
                              "n_funds": [int(v) for v in pfx.n]}

    # ============ 4 领先滞后（资金 t 与 纳指 t−k 的相关；k>0 = 行情在前）
    lags = [2, 1, 0, -1, -2]
    def lagcorr(flow, ret):
        res = []
        for k in lags:
            r, n = corr(flow, ret.shift(k))
            res.append({"k": k, "r": r2(r, 3), "n": n, "sig": (r is not None and abs(r) > 2 / math.sqrt(max(n, 1)))})
        return res
    cw_ret = c.ret
    out["leadlag"] = {"labels": ["行情早 2 期", "行情早 1 期", "同期", "资金早 1 期", "资金早 2 期"], "series": [
        {"key": "passive_nport", "name": "被动纳指基金（月）", "freq": "月", "rows": lagcorr(pf.pct, mret)},
        {"key": "ici_etf", "name": "美国股票 ETF（月）", "freq": "月", "rows": lagcorr(etfm, mret)},
        {"key": "ici_mf", "name": "美国股票共同基金（月）", "freq": "月", "rows": lagcorr(mfm, mret)},
        {"key": "cftc_am", "name": "期货·资产管理人（周）", "freq": "周", "rows": lagcorr(c.am_chg, cw_ret)},
        {"key": "cftc_lev", "name": "期货·杠杆基金（周）", "freq": "周", "rows": lagcorr(c.lev_chg, cw_ret)},
        {"key": "lev_etf", "name": "杠杆/反向 ETF（日）", "freq": "日", "rows": lagcorr(lvd.pct, lvd.ndx_ret)},
    ]}

    # ============ 5 杠杆 ETF 逆势散点（周）
    w = lvw.dropna(subset=["pct", "ndx_ret"])
    w = w[w.index >= "2015-01-01"]
    slope = float(np.polyfit(w.ndx_ret, w.pct, 1)[0]) if len(w) > 10 else None
    rr, nn = corr(w.pct, w.ndx_ret)
    dn = w[w.ndx_ret < -0.03].pct.mean(); upw = w[w.ndx_ret > 0.03].pct.mean()
    out["lev_scatter"] = {"pts": [[r2(a, 4), r2(b, 4), d.strftime("%Y-%m-%d")] for d, a, b in zip(w.index, w.ndx_ret, w.pct)],
                          "r": r2(rr, 3), "n": nn, "slope": r2(slope, 3), "after_drop": r2(dn, 4), "after_rise": r2(upw, 4),
                          "aum_now": r2(lv[lv.date == lv.date.max()].aum.sum() / 1e8, 0)}
    lv_y = lvd.flow.groupby(lvd.index.year).sum() / 1e8
    out["lev_yearly"] = {str(k): r2(v, 0) for k, v in lv_y.items()}

    # ============ 6 期货持仓走势（周）
    out["cftc"] = {"dates": [d.strftime("%Y-%m-%d") for d in c.index],
                   "am": [r2(v, 4) for v in c.am_net_pct_oi], "lev": [r2(v, 4) for v in c.lev_net_pct_oi],
                   "dealer": [r2(v, 4) for v in c.dealer_net_pct_oi], "oi": [int(v) for v in c.oi],
                   "phases": [[n, s, e] for n, s, e in PHASES]}
    qmm = cm_chg.am_net_pct_oi.dropna()
    qend = qmm[qmm.index.month.isin([3, 6, 9, 12])]; other = qmm[~qmm.index.month.isin([3, 6, 9, 12])]
    lvm_ = cm_chg.lev_net_pct_oi.dropna()
    sig_months = {k: [int(m) for m, g in ser.groupby(ser.index.month) if (tstat(g) or 0) and abs(tstat(g)) > 2] for k, ser in [("am", qmm), ("lev", lvm_)]}
    ph_am = {n: r2(c.loc[a:b].am_net_pct_oi.mean(), 3) for n, a, b in PHASES}
    out["cftc_stat"] = {"am_qend_mean": r2(qend.mean(), 4), "am_qend_t": r2(tstat(qend), 2), "am_other_mean": r2(other.mean(), 4),
                        "sig_months": sig_months, "phase_am": ph_am, "n_tests": 24,
                        "am_now": r2(c.am_net_pct_oi.iloc[-1], 3), "lev_now": r2(c.lev_net_pct_oi.iloc[-1], 3),
                        "am_mean": r2(c.am_net_pct_oi.mean(), 3), "lev_mean": r2(c.lev_net_pct_oi.mean(), 3),
                        "last_date": c.index.max().strftime("%Y-%m-%d")}

    # ============ 7 事件研究
    ev = T["hf_events"].copy(); ev["date"] = pd.to_datetime(ev.date)
    days = mk.index
    def third_friday(y, m):
        d0 = pd.Timestamp(y, m, 15); return d0 + pd.Timedelta(days=(4 - d0.weekday()) % 7)
    ctrl = []
    for y in range(days.min().year, days.max().year + 1):
        for m in [1, 2, 4, 5, 7, 8, 10, 11]:
            d = third_friday(y, m); s = days[days <= d]
            if len(s) and d <= days.max(): ctrl.append(s[-1])
    ev = pd.concat([ev, pd.DataFrame({"date": ctrl, "event_type": "opex_monthly", "label": "普通月度期权到期日（对照）"})])
    mk["av_qqq"] = mk.qqq_dollar_vol / mk.qqq_dollar_vol.shift(6).rolling(20, min_periods=15).median() - 1
    mk["av_cons"] = mk.cons_dollar_vol / mk.cons_dollar_vol.shift(6).rolling(20, min_periods=15).median() - 1
    mk["dvxn"] = mk.vxn_close.diff()
    pos = {d: i for i, d in enumerate(days)}
    recs = []
    for _, e in ev.iterrows():
        if e.date not in pos: continue
        i = pos[e.date]
        if i + 5 >= len(days) or i - 5 < 0: continue
        for k in range(-5, 6):
            r = mk.iloc[i + k]
            recs.append({"type": e.event_type, "date": e.date, "k": k, "av_qqq": r.av_qqq, "av_cons": r.av_cons, "ret": r.ndx_ret, "dvxn": r.dvxn})
    R = pd.DataFrame(recs)
    names = {"rebalance_q": "季度调仓日（3/6/9 月）", "annual_recon": "12 月年度重构日", "quarter_end": "季末最后交易日",
             "opex_monthly": "普通月度期权到期日（对照）", "russell_recon": "罗素年度重构日（干扰项）"}
    curves = {}
    for t in names:
        g = R[R.type == t]
        curves[t] = {"av_cons": [r2(g[g.k == k].av_cons.mean(), 4) for k in range(-5, 6)],
                     "av_qqq": [r2(g[g.k == k].av_qqq.mean(), 4) for k in range(-5, 6)]}
    base5 = (1 + mk.ndx_ret).rolling(5).apply(np.prod, raw=True) - 1
    table = []
    for t, nm in names.items():
        g = R[R.type == t]
        if g.empty: continue
        d0 = g[g.k == 0]
        pre = g[g.k.between(-5, -1)].groupby("date").ret.apply(lambda x: (1 + x).prod() - 1)
        post = g[g.k.between(1, 5)].groupby("date").ret.apply(lambda x: (1 + x).prod() - 1)
        table.append({"type": t, "name": nm, "n": int(d0.date.nunique()), "n_cons": int(d0.av_cons.notna().sum()),
                      "first": d0.date.min().strftime("%Y-%m"),
                      "av_cons0": r2(d0.av_cons.mean(), 4), "av_cons0_t": r2(tstat(d0.av_cons), 1),
                      "av_qqq0": r2(d0.av_qqq.mean(), 4), "av_qqq0_t": r2(tstat(d0.av_qqq), 1),
                      "ret0": r2(d0.ret.mean(), 5), "ret0_t": r2(tstat(d0.ret), 1),
                      "pre5": r2(pre.mean(), 4), "pre5_t": r2(tstat(pre - base5.mean()), 1),
                      "post5": r2(post.mean(), 4), "post5_t": r2(tstat(post - base5.mean()), 1),
                      "dvxn0": r2(d0.dvxn.mean(), 2), "dvxn0_t": r2(tstat(d0.dvxn), 1)})
    allday = {"av_cons": r2(mk.av_cons.mean(), 4), "av_qqq": r2(mk.av_qqq.mean(), 4), "ret5": r2(base5.mean(), 4), "ret1": r2(mk.ndx_ret.mean(), 5)}
    out["events"] = {"k": list(range(-5, 6)), "names": names, "curves": curves, "table": table, "allday": allday}

    # ============ 8 阶段对比
    ph = []
    for n, s, e in PHASES:
        m = mk.loc[s:e]
        if m.empty: continue
        yrs = (m.index.max() - m.index.min()).days / 365.25
        ret_ann = (m.ndx_close.iloc[-1] / m.ndx_close.iloc[0]) ** (1 / yrs) - 1 if yrs > 0.5 else None
        cc = c.loc[s:e]; lvv = lvd.loc[s:e]; pp = pf.loc[s:e]
        mm = mret.loc[s:e]
        ph.append({"phase": n, "ret_ann": r2(ret_ann, 4), "vol_ann": r2(m.ndx_ret.std() * math.sqrt(252), 4), "vxn": r2(m.vxn_close.mean(), 1),
                   "am": r2(cc.am_net_pct_oi.mean(), 3), "lev": r2(cc.lev_net_pct_oi.mean(), 3),
                   "lev_etf_flow_yi": r2(lvv.flow.sum() / 1e8, 0) if len(lvv) else None,
                   "passive_month": r2(pp.pct.mean(), 4) if len(pp) else None,
                   "best_m": int(mm.groupby(mm.index.month).mean().idxmax()) if len(mm) > 12 else None,
                   "worst_m": int(mm.groupby(mm.index.month).mean().idxmin()) if len(mm) > 12 else None})
    out["phases"] = ph

    # ============ 9 资金流与波动（周）
    rvw = mk.ndx_ret.rolling(5).std() * math.sqrt(252)
    vx = mk.vxn_close
    def volrow(name, s, idx_dates):
        s = s.abs()
        rv_now = rvw.reindex(idx_dates, method="ffill"); rv_next = rv_now.shift(-1)
        dv_next = vx.reindex(idx_dates, method="ffill").diff().shift(-1)
        a, na = corr(s, rv_now); b, nb = corr(s, rv_next); cc_, nc = corr(s, dv_next)
        return {"name": name, "rv_now": r2(a, 3), "rv_next": r2(b, 3), "dvxn_next": r2(cc_, 3), "n": nb}
    out["vol_link"] = [volrow("杠杆/反向 ETF 周净申赎（绝对值）", lvw.pct, lvw.index),
                       volrow("期货·资产管理人 周净多变化（绝对值）", c.am_chg, c.index),
                       volrow("期货·杠杆基金 周净多变化（绝对值）", c.lev_chg, c.index)]
    # 杠杆 ETF：大额净申赎周之后 1 周波动 vs 平时
    q = lvw.pct.abs().quantile(0.9)
    nxt = rvw.reindex(lvw.index, method="ffill").shift(-1)
    out["vol_big_flow"] = {"big_next_rv": r2(nxt[lvw.pct.abs() >= q].mean(), 4), "other_next_rv": r2(nxt[lvw.pct.abs() < q].mean(), 4)}

    # ============ 13F 季度交叉验证（取已有 seasonality.json）
    try:
        seas = json.load(open(os.path.join(DOCS, "data", "seasonality.json"), encoding="utf-8"))
        s13 = {f"{r['type']}|{r['cal_q']}": r.get("flow_pct_mean") for r in seas if r.get("tier") == "全部" and r["type"] in ("active", "passive")}
    except Exception:
        s13 = {}
    out["s13f"] = {k: r2(v, 5) for k, v in s13.items()}

    # ============ 覆盖范围
    out["coverage"] = [
        {"src": "CFTC 金融期货持仓（TFF）", "freq": "周（周二持仓，周五公布）", "range": f"{c.index.min():%Y-%m} → {c.index.max():%Y-%m-%d}", "n": f"{len(c)} 周"},
        {"src": "ProShares 纳指杠杆/反向 ETF（TQQQ、QLD、SQQQ、QID、PSQ）", "freq": "日", "range": f"{lv.date.min():%Y-%m} → {lv.date.max():%Y-%m-%d}", "n": f"{lv.date.nunique()} 日"},
        {"src": "ICI 基金流量（美国股票型共同基金、ETF）", "freq": "月 / 周（每周三公布）", "range": f"月度 {ici_stat['start']} → {ici_stat['end']}；周度从 {min(apw.index) if len(apw) else '–'} 起逐周累积", "n": f"{ici_stat['n_months']} 个月 + {len(apw)} 周"},
        {"src": "N-PORT 纳指100基金月度申赎（10 只）", "freq": "月（季报内含 3 个月）", "range": f"{pf.index.min():%Y-%m} → {pf.index.max():%Y-%m}", "n": f"{len(pf)} 个月"},
        {"src": "行情 ^NDX、^VXN、QQQ、成分股成交额", "freq": "日", "range": f"{mk.index.min():%Y-%m} → {mk.index.max():%Y-%m-%d}（成分股成交额 2019 起）", "n": f"{len(mk)} 日"},
    ]
    out["passive_monthly_pos_share"] = r2((pf.pct > 0).mean(), 3)
    out["findings"] = findings(out)
    out["summary"] = summary(out)
    out["cards"] = cards(out)
    s = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    s = re.sub(r"\bNaN\b|\b-?Infinity\b", "null", s)
    os.makedirs(os.path.dirname(OUTJ), exist_ok=True)
    open(OUTJ, "w", encoding="utf-8").write(s)
    print("写入", OUTJ, f"{len(s)/1024:.0f} KB")
    for x in out["findings"]:
        print("-", x["title"], "：", x["text"])


def pct(x, d=1):
    return "–" if x is None else f"{x*100:+.{d}f}%"


def findings(o):
    """按数据生成朴素结论（数据更新后数字随之变化，措辞按显著性切换）。每条两三句。"""
    F = []
    ll = {x["key"]: {r["k"]: r for r in x["rows"]} for x in o["leadlag"]["series"]}
    names = {x["key"]: x["name"].split("（")[0] for x in o["leadlag"]["series"]}
    lead1 = [abs(ll[k][-1]["r"]) for k in ll if ll[k][-1]["r"] is not None]
    lead_sig = [(names[k], j, ll[k][j]["r"], ll[k][j]["n"]) for k in ll for j in (-1, -2) if ll[k][j]["sig"]]
    txt = (f"被动纳指基金和期货资产管理人与当期涨跌同向（相关 {ll['passive_nport'][0]['r']:.2f}、{ll['cftc_am'][0]['r']:.2f}），"
           f"杠杆 ETF 反向（{ll['lev_etf'][0]['r']:.2f}）。用本期资金预测下一期涨跌，相关都在 ±{max(lead1):.2f} 以内。")
    if lead_sig:
        nm, j, r, n = lead_sig[0]
        txt += f"{nm}领先 {abs(j)} 个月的 {r:.2f} 是唯一例外，只有 {n} 个样本，待观察。"
    F.append({"title": "资金跟着行情走，不领先行情", "text": txt})

    st = o["ici_stat"]; a13 = o["s13f"].get("active|Q4"); p13 = o["s13f"].get("passive|Q4")
    every = "月月净流出" if st["mf_neg_share"] == 1 else f"{st['mf_neg_share']*100:.0f}% 的月份净流出"
    txt = (f"美国股票共同基金{every}，10、12 月最多（月均 {abs(st['mf_oct_dec_mean']):.0f} 亿美元，其他月份 {abs(st['mf_other_mean']):.0f} 亿）；"
           f"股票 ETF 11、12 月流入最多（{st['etf_nov_dec_mean']:.0f} 亿，其他月份 {st['etf_other_mean']:.0f} 亿）。")
    if a13 is not None and p13 is not None:
        txt += f"13F 的 Q4 同样是主动减仓（{abs(a13)*100:.2f}%）、被动加仓（{p13*100:.2f}%）最多的季度。"
    F.append({"title": "年末是主动转被动最集中的时候", "text": txt})

    ev = {r["type"]: r for r in o["events"]["table"]}
    rq, ar, qe, op = ev.get("rebalance_q"), ev.get("annual_recon"), ev.get("quarter_end"), ev.get("opex_monthly")
    if rq and ar and op:
        quiet = all(abs(x[k] or 0) < 2 for x in (rq, ar) for k in ("ret0_t", "pre5_t", "post5_t", "dvxn0_t"))
        txt = (f"季度调仓日成分股成交额比常态高 {rq['av_cons0']*100:.0f}%，12 月年度重构日高 {ar['av_cons0']*100:.0f}%，普通期权到期日只高 {op['av_cons0']*100:.0f}%。")
        txt += ("但前后 5 天的纳指涨跌和 VXN 与平时没有显著差别。" if quiet else "前后 5 天的涨跌或 VXN 有一项显著，见事件表。")
        if qe and qe["av_cons0"] < 0.05: txt += "季末最后一天不放量。"
        F.append({"title": "调仓日只放量，不改变价格和波动", "text": txt})

    ls = o["lev_scatter"]
    sr = {r["key"]: r["values"] for r in o["season"]["rows"]}
    mb = sr["ndx_ret"].index(max(v for v in sr["ndx_ret"] if v is not None)) + 1
    ml = sr["lev_etf"].index(min(v for v in sr["lev_etf"] if v is not None)) + 1
    txt = (f"周跌幅超过 3% 时平均净买入 {abs(ls['after_drop'])*100:.1f}% 的敞口，周涨幅超过 3% 时净卖出 {abs(ls['after_rise'])*100:.1f}%（相关 {ls['r']:.2f}）。")
    txt += (f"{mb} 月纳指最强，它赎回也最多。" if mb == ml else f"纳指最强的是 {mb} 月，它赎回最多的是 {ml} 月。")
    F.append({"title": "杠杆 ETF 的散户资金是逆势的", "text": txt})

    cs = o["cftc_stat"]; ph = cs["phase_am"]; lo = min(ph.items(), key=lambda x: x[1] if x[1] is not None else 9)
    txt = (f"期货资产管理人没有季末加仓的规律（3/6/9/12 月 t = {cs['am_qend_t']:.1f}），"
           f"但净多头随阶段大幅起落：{lo[0].split(' ')[0]} 年{lo[0].split(' ')[1][-2:]}只有 {lo[1]*100:.0f}%，目前 {cs['am_now']*100:.0f}%。")
    F.append({"title": "期货仓位看阶段，不看季节", "text": txt})

    srow = {r["key"]: r for r in o["season"]["rows"]}; p = srow["passive_nport"]
    sig = [i + 1 for i, t in enumerate(p["t"]) if t is not None and t > 2]
    worst = min([(v, i + 1) for i, v in enumerate(p["values"]) if v is not None])
    yrs = int(p["end"][:4]) - int(p["start"][:4])
    txt = (f"{o['passive_monthly_pos_share']*100:.0f}% 的月份是净申购；"
           + (f"{'、'.join(map(str, sig))} 月明显多于其他月份，" if sig else "没有哪个月份明显多于其他月份，")
           + f"{worst[1]} 月最弱。样本约 {yrs} 年，只作参考。")
    F.append({"title": "被动纳指基金的月份规律", "text": txt})

    vl = o["vol_link"]
    txt = (f"换仓力度和下一周纳指波动的相关只有 {min(x['rv_next'] for x in vl):.2f}–{max(x['rv_next'] for x in vl):.2f}，"
           "对下一周 VXN 变化没有解释力。大额申赎多发生在已经大幅波动的那一周。")
    F.append({"title": "换仓力度和波动只有弱关联", "text": txt})
    return F


def summary(o):
    """一段话回答“季节性换仓对纳指的影响”。"""
    ev = {r["type"]: r for r in o["events"]["table"]}
    st = o["ici_stat"]
    return ("季节性换仓确实存在，但它对纳指的影响主要体现在“量”上，不在“价”上。"
            f"规律最清楚的有两处：一是年末（10–12 月）主动共同基金集中流出、ETF 集中流入，13F 季报的 Q4 也是主动减仓、被动加仓最多的季度；"
            f"二是指数调仓日成分股成交额放大 {ev['rebalance_q']['av_cons0']*100:.0f}%–{ev['annual_recon']['av_cons0']*100:.0f}%。"
            "但无论月度还是调仓日前后，资金流都没有提前反映到纳指涨跌和波动上：被动和机构资金跟着行情同向走，杠杆 ETF 的散户资金逆着行情走，两者都不预测下一期。"
            "所以跟踪的重点是：用年末换仓和调仓日判断流动性与成交结构，用期货仓位和 13F 存量判断所处阶段，不要把月份规律直接当成涨跌信号。")


def cards(o):
    """每张图下面的一句话结论。"""
    C = {}
    rows = {r["key"]: r for r in o["season"]["rows"]}
    nr = rows["ndx_ret"]["values"]; best = nr.index(max(nr)) + 1; worst = nr.index(min(nr)) + 1
    st = o["ici_stat"]; pc = o["season"]["profile_corr_with_ndx"].get("lev_etf")
    psig = [i + 1 for i, t in enumerate(rows["passive_nport"]["t"]) if t is not None and t > 2] or ["无"]
    C["season"] = (f"纳指 {best} 月平均涨得最多、{worst} 月最弱。被动纳指基金 {'、'.join(map(str, psig))} 月申购最稳；"
                   f"共同基金 {st['mf_worst_months'][0]}、{st['mf_worst_months'][1]} 月流出最多，ETF {st['etf_best_months'][0]}、{st['etf_best_months'][1]} 月流入最多；"
                   f"杠杆 ETF 的月份规律和纳指涨跌相反（相关 {pc:.2f}）。")
    nsig = sum(1 for k in ("cftc_am", "cftc_lev") for t in rows[k]["t"] if t is not None and abs(t) > 2)
    C["season"] += f"期货两类机构 24 个格子里只有 {nsig} 个 t 超过 2，接近偶然水平，看不出稳定的月份规律。"
    C["ici"] = (f"共同基金月月净流出：10、12 月平均流出 {abs(st['mf_oct_dec_mean']):.0f} 亿美元，其他月份 {abs(st['mf_other_mean']):.0f} 亿。"
                f"ETF 11、12 月平均流入 {st['etf_nov_dec_mean']:.0f} 亿，其他月份 {st['etf_other_mean']:.0f} 亿。灰色柱是统计重分类（基金转出 ICI 统计范围），不是真实赎回，分析时已剔除。")
    ll = {x["key"]: {r["k"]: r for r in x["rows"]} for x in o["leadlag"]["series"]}
    C["passive"] = (f"申购多发生在上涨的月份（与当月涨跌相关 {ll['passive_nport'][0]['r']:.2f}），"
                    f"和下个月涨跌基本无关（{ll['passive_nport'][-1]['r']:.2f}）。{o['passive_monthly_pos_share']*100:.0f}% 的月份是净申购。")
    lead_sig = [(x["name"], r["k"], r["r"], r["n"]) for x in o["leadlag"]["series"] for r in x["rows"] if r["k"] < 0 and r["sig"]]
    C["lag"] = "带 * 的格子集中在“同期”和“行情在前”两列，“资金在前”两列的数字都很小：资金跟着行情动，用它预测下一期涨跌基本无效。"
    if lead_sig:
        C["lag"] += f"{lead_sig[0][0]}领先 {abs(lead_sig[0][1])} 期的 {lead_sig[0][2]:.2f} 是唯一例外，样本只有 {lead_sig[0][3]} 个，待观察。"
    ls = o["lev_scatter"]
    C["lev"] = (f"点从左上到右下排列（相关 {ls['r']:.2f}）：纳指跌得越多，杠杆 ETF 净买入越多；涨得越多，净卖出越多。"
                f"目前这 5 只 ETF 规模约 {ls['aum_now']:.0f} 亿美元。")
    cs = o["cftc_stat"]
    C["cftc"] = (f"资产管理人净多头随阶段起落：2022 年熊市降到 {cs['phase_am']['2022 加息熊市']*100:.0f}%，最新 {cs['am_now']*100:.0f}%。"
                 f"按月份看没有固定的季末加仓（3/6/9/12 月 t = {cs['am_qend_t']:.1f}）。")
    ev = {r["type"]: r for r in o["events"]["table"]}
    after = [v for v in o["events"]["curves"]["annual_recon"]["av_cons"][7:] if v is not None]
    after = sum(after) / len(after) if after else 0
    quiet = all(abs(ev[t][k] or 0) < 2 for t in ("rebalance_q", "annual_recon") for k in ("ret0_t", "pre5_t", "post5_t", "dvxn0_t"))
    C["events"] = (f"调仓日当天成分股成交额跳升（季度 {ev['rebalance_q']['av_cons0']*100:+.0f}%，12 月 {ev['annual_recon']['av_cons0']*100:+.0f}%），第二天就回落；"
                   f"12 月重构后进入假期，成交额比常态低 {abs(after)*100:.0f}% 左右。普通期权到期日只有 {ev['opex_monthly']['av_cons0']*100:+.0f}%，季末最后一天 {ev['quarter_end']['av_cons0']*100:+.0f}%。"
                   + ("表里调仓日前后 5 天的涨跌和 VXN 变化 t 值都不到 2，调仓不改变价格方向。" if quiet else "表里调仓日前后有一项 t 值超过 2，需要留意。"))
    ph = {x["phase"]: x for x in o["phases"]}
    bear = ph.get("2022 加息熊市", {}); ai = ph.get("2023– AI 行情", {})
    C["phases"] = (f"2022 年熊市里杠杆 ETF 净买入 {bear.get('lev_etf_flow_yi', 0):.0f} 亿美元、期货资产管理人净多降到 {bear.get('am', 0)*100:.0f}%；"
                   f"2023 年以来的上涨中杠杆 ETF 净卖出 {abs(ai.get('lev_etf_flow_yi', 0)):.0f} 亿、资产管理人回到 {ai.get('am', 0)*100:.0f}%。"
                   "五个阶段里杠杆 ETF 只有熊市那一年是净买入。")
    vl = o["vol_link"]
    C["vol"] = (f"换仓力度和当周波动的相关是 {min(x['rv_now'] for x in vl):.2f}–{max(x['rv_now'] for x in vl):.2f}，和下一周是 {min(x['rv_next'] for x in vl):.2f}–{max(x['rv_next'] for x in vl):.2f}，都很弱；"
                f"和下一周 VXN 变化的相关在 {min(x['dvxn_next'] for x in vl):.2f} 到 {max(x['dvxn_next'] for x in vl):.2f}，没有解释力。")
    return C


if __name__ == "__main__":
    main()
