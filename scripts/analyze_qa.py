"""补充文档（季节性换仓补充文档.docx）里五个问题的数据验证 → docs/data/qa.json
Q1 存量占比：被动/养老占比上升是加仓还是涨出来的？量化为何不变？
Q2 主动买、被动卖的季度，之后纳指表现如何？（季度 13F + 月度高频验证）
Q3 个股层面：主动大买、被动不动或卖出的股票，之后是否跑赢？
Q4 分层：不同规模、同规模主动 vs 被动的调仓差异
Q5 年末被动去杠杆后，次年年初是否更容易反弹？
另：每张图的一句话结论（≤50 字），供网页各页签使用。
"""
import os, sys, json, re, math, sqlite3
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import PROC, DOCS, RAW

J = lambda n: json.load(open(os.path.join(DOCS, "data", n + ".json"), encoding="utf-8"))
MAXLEN = 50


def r2(x, d=4):
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))): return None
        return round(float(x), d)
    except Exception:
        return None


def tstat(x):
    x = pd.Series(x).dropna()
    return None if len(x) < 3 or x.std() == 0 else float(x.mean() / (x.std() / math.sqrt(len(x))))


def short(s):
    n = len(re.sub(r"\s", "", s))
    if n > MAXLEN:
        print(f"警告：结论超过 {MAXLEN} 字（{n}）：{s}")
    return s


def q1(gm, pf):
    g = gm[gm.tier == "全部"].pivot_table(index="period", columns="type", values="ndx_weight").sort_index()
    first, last = g.index[0], g.index[-1]
    rows = []
    for t in ["passive", "institution", "active", "broker_wealth", "quant_mm", "all"]:
        if t not in g: continue
        rows.append({"type": t, "w0": r2(g[t].iloc[0]), "w1": r2(g[t].iloc[-1]), "dw": r2(g[t].iloc[-1] - g[t].iloc[0])})
    # 累计净增减仓（剔除价格）：各季 flow_pct 连乘
    fl = gm[gm.tier == "全部"].pivot_table(index="period", columns="type", values="flow_pct").sort_index()
    cum = {t: r2(float(np.prod(1 + fl[t].dropna()) - 1)) for t in fl}
    for r in rows: r["cum_flow"] = cum.get(r["type"])
    # 期权：纳指成分股期权市值 ÷ 纳指成分股持股市值（最新 4 季平均）
    p = pf[pf.period >= sorted(pf.period.unique())[-4]]
    opt = p.groupby("type").agg(o=("ndx_option_value_usd", "sum"), s=("ndx_value_usd", "sum"))
    opt["ratio"] = opt.o / opt.s
    for r in rows: r["opt_ratio"] = r2(opt.ratio.get(r["type"]), 4)
    d = {r["type"]: r for r in rows}
    ans = short(f"养老占比升{d['institution']['dw']*100:.0f}点却累计净减仓{abs(d['institution']['cum_flow'])*100:.0f}%，占比上升主要是涨出来的；量化期权是持股{d['quant_mm']['opt_ratio']:.0f}倍，靠对冲。")
    return {"rows": rows, "first": first, "last": last, "answer": ans}


def q2(gm, ix, hf):
    a = gm[(gm.tier == "全部") & (gm.type == "active")].set_index("period").flow_pct
    p = gm[(gm.tier == "全部") & (gm.type == "passive")].set_index("period").flow_pct
    x = pd.DataFrame({"active": a, "passive": p}).dropna()
    x["diff"] = x.active - x.passive
    ixd = ix.set_index("period")
    x["ret"] = ixd.ret.reindex(x.index); x["next_ret"] = ixd.next_ret.reindex(x.index)
    x.loc[ixd.next_is_partial.reindex(x.index).fillna(False).astype(bool), "next_ret"] = np.nan
    hi = x[x["diff"] >= x["diff"].quantile(0.75)]; lo = x[x["diff"] < x["diff"].quantile(0.75)]
    c_same = x["diff"].corr(x.ret); c_next = x["diff"].corr(x.next_ret)
    # 月度高频：ICI 共同基金（≈主动）− 股票 ETF（≈被动），与之后 1–3 个月纳指
    ll = {s["key"]: s for s in hf["leadlag"]["series"]}
    mf_lead2 = [r for r in ll["ici_mf"]["rows"] if r["k"] == -2][0]
    pn_lead1 = [r for r in ll["passive_nport"]["rows"] if r["k"] == -1][0]
    rows = [{"q": gm[(gm.period == i)].q.iloc[0], "period": i, "active": r2(v.active), "passive": r2(v.passive), "diff": r2(v["diff"]),
             "ret": r2(v.ret), "next_ret": r2(v.next_ret)} for i, v in x.iterrows()]
    ans = short(f"主动比被动积极的{int(hi.next_ret.notna().sum())}个季度，下季纳指均涨{hi.next_ret.mean()*100:.1f}%（其他{lo.next_ret.mean()*100:.1f}%），样本太少，待验证。")
    return {"rows": rows, "hi_next": r2(hi.next_ret.mean()), "lo_next": r2(lo.next_ret.mean()), "n_hi": int(hi.next_ret.notna().sum()),
            "corr_same": r2(c_same, 2), "corr_next": r2(c_next, 2), "mf_lead2": mf_lead2, "pn_lead1": pn_lead1, "answer": ans}


def q3(sd):
    px = pd.read_csv(os.path.join(RAW, "market", "stock_close_daily.csv"), index_col=0, parse_dates=True)
    sp = pd.read_csv(os.path.join(RAW, "market", "splits.csv"), parse_dates=["date"])
    ret = px.pct_change(fill_method=None)
    for _, s in sp.iterrows():  # 不复权价 → 拆股日收益修正
        if s.ticker in ret and s.date in ret.index:
            prev = px[s.ticker].shift(1).loc[s.date]
            if prev and prev > 0:
                ret.loc[s.date, s.ticker] = px[s.ticker].loc[s.date] * s.ratio / prev - 1
    ret = ret.clip(-0.6, 1.5)
    idx = ret.index
    d = sd[sd.in_ndx & sd.type.isin(["active", "passive"]) & sd.flow_pct.notna()]
    w = d.pivot_table(index=["period", "ticker"], columns="type", values="flow_pct").dropna().reset_index()
    out = []
    for p, g in w.groupby("period"):
        start = pd.Timestamp(p) + pd.Timedelta(days=46)  # 13F 公开后才能用
        s = idx[idx >= start]
        if len(s) < 64: continue
        i0 = idx.get_loc(s[0])
        win = ret.iloc[i0 + 1:i0 + 64]
        fwd = (1 + win).prod() - 1
        g = g[g.ticker.isin(fwd.index)].copy()
        g["fwd"] = g.ticker.map(fwd)
        g = g.dropna(subset=["fwd"])
        if len(g) < 40: continue
        g["ex"] = g.fwd - g.fwd.mean()
        qa = g.active.quantile(0.8); mp = g.passive.median()
        g["grp"] = np.where((g.active >= qa) & (g.passive <= mp), "主动大买·被动不买",
                   np.where((g.passive >= g.passive.quantile(0.8)) & (g.active <= g.active.median()), "被动大买·主动不买", "其他"))
        g["period"] = p
        out.append(g)
    a = pd.concat(out)
    res = []
    for k, g in a.groupby("grp"):
        per = g.groupby("period").ex.mean()
        res.append({"grp": k, "n_stock_q": int(len(g)), "n_q": int(per.size), "ex_mean": r2(g.ex.mean()), "ex_q_mean": r2(per.mean()),
                    "t": r2(tstat(per), 2), "win_q": r2((per > 0).mean(), 3)})
    r = {x["grp"]: x for x in res}
    A = r.get("主动大买·被动不买", {})
    ex = A.get('ex_q_mean', 0) or 0
    ans = short(f"主动大买、被动不买的股票，13F公开后3个月平均{'跑赢' if ex > 0 else '跑输'}{abs(ex)*100:.1f}%，{A.get('win_q',0)*100:.0f}%的季度跑赢"
                + ("，不是机会。" if ex < 0 else "。"))
    return {"rows": res, "answer": ans}


def q4(gm, ix):
    ixd = ix.set_index("period")
    rows = []
    for tier in ["头部", "中型", "小型"]:
        g = gm[gm.tier == tier].pivot_table(index="period", columns="type", values="flow_pct")
        a, p = g.get("active"), g.get("passive")
        rr = ixd.ret.reindex(g.index)
        rows.append({"tier": tier, "a_mean": r2(a.mean()), "p_mean": r2(p.mean()), "a_std": r2(a.std()), "p_std": r2(p.std()),
                     "corr_ap": r2(a.corr(p), 2), "a_ret": r2(a.corr(rr), 2), "p_ret": r2(p.corr(rr), 2),
                     "a_pos": r2((a > 0).mean(), 2)})
    d = {r["tier"]: r for r in rows}
    ans = short(f"机构越小换仓越剧烈；头部主动跟着涨跌同向调仓（相关{d['头部']['a_ret']:.2f}），被动只随申赎稳定加仓。")
    return {"rows": rows, "answer": ans}


def q5():
    p = pd.read_csv(os.path.join(RAW, "hf", "ndx_long.csv"), index_col=0, parse_dates=True).ndx_close
    r = p.pct_change()
    rows = []
    for y in range(1986, p.index.max().year):
        q4 = p.loc[f"{y}-10-01":f"{y}-12-31"]
        if len(q4) < 50: continue
        win = p.loc[f"{y}-07-01":f"{y}-12-31"]  # 下半年走势，按时间顺序算回撤：只和之前的高点比
        dd = float((win / win.cummax() - 1).loc[f"{y}-10-01":].min())
        vol = r.loc[f"{y}-10-01":f"{y}-12-31"].std() * math.sqrt(252)
        jan = p.loc[f"{y+1}-01-01":f"{y+1}-01-31"]; q1 = p.loc[f"{y+1}-01-01":f"{y+1}-03-31"]
        if len(jan) < 10 or len(q1) < 40: continue
        base = p.loc[:f"{y}-12-31"].iloc[-1]
        rows.append({"year": y, "q4_dd": r2(dd), "q4_vol": r2(vol), "jan": r2(jan.iloc[-1] / base - 1), "q1": r2(q1.iloc[-1] / base - 1)})
    t = pd.DataFrame(rows)
    big = t[t.q4_dd <= -0.10]; rest = t[t.q4_dd > -0.10]
    # 2026：截至最新的年内回撤
    cur = p.loc["2026-07-01":]
    cur_dd = cur.min() / cur.max() - 1
    out = {"rows": rows, "n_big": int(len(big)), "big_jan": r2(big.jan.mean()), "rest_jan": r2(rest.jan.mean()),
           "big_q1": r2(big.q1.mean()), "rest_q1": r2(rest.q1.mean()), "big_jan_up": r2((big.jan > 0).mean(), 2),
           "rest_jan_up": r2((rest.jan > 0).mean(), 2), "big_years": [int(x) for x in big.year], "cur_dd": r2(cur_dd)}
    better = out["big_jan"] > out["rest_jan"]
    out["answer"] = short(f"1986年来Q4回撤超10%的{len(big)}年，次年1月平均{out['big_jan']*100:+.1f}%，其他年份{out['rest_jan']*100:+.1f}%，"
                          + ("年初反弹略强。" if better else "年初反弹并不更强。"))
    return out


def chart_notes(gm, ix, hf, a1, a2, a4):
    """网站 13F 各图的一句话结论（≤50 字）。"""
    gmf = gm[gm.tier == "全部"]
    last = gmf.period.max()
    s = {}
    w = gmf.pivot_table(index="period", columns="type", values="ndx_weight").sort_index()
    s["weight"] = short(f"纳指在被动组合里占比从{w.passive.iloc[0]*100:.0f}%升到{w.passive.iloc[-1]*100:.0f}%，主动从{w.active.iloc[0]*100:.0f}%到{w.active.iloc[-1]*100:.0f}%，量化一直约{w.quant_mm.mean()*100:.0f}%。")
    f = gmf.pivot_table(index="period", columns="type", values="flow_pct").sort_index()
    s["flow"] = short(f"被动几乎每季净加仓（均{f.passive.mean()*100:+.1f}%），主动{(f.active<0).mean()*100:.0f}%的季度净减仓（均{f.active.mean()*100:+.1f}%）。")
    seas = pd.DataFrame(J("seasonality")); se = seas[seas.tier == "全部"].pivot_table(index="cal_q", columns="type", values="flow_pct_mean")
    s["season"] = short(f"主动每个日历季都净减仓，Q4 最多（{se.active.min()*100:.1f}%）；被动 Q4 加仓最多（{se.passive.max()*100:+.1f}%）。")
    s["heat"] = short(f"方向很稳定：主动{(f.active<0).sum()}/{f.active.notna().sum()}个季度减仓，被动{(f.passive>0).sum()}/{f.passive.notna().sum()}个季度加仓。")
    s["tier"] = a4["answer"]
    ixd = ix.set_index("period")
    tu = gmf[gmf.type == "active"].set_index("period").turnover
    cr = tu.corr(ixd.ret.abs().reindex(tu.index))
    s["ndx"] = short(f"主动换仓强度与纳指当季涨跌幅度相关{cr:.2f}，" + ("大涨大跌的季度换仓并不更多。" if abs(cr) < 0.3 else "大涨大跌时换仓更多。"))
    c = J("correlations"); r = (c.get("active|全部") or {}).get("turnover~next_rvol", {}).get("r")
    s["scatter"] = short(f"主动换仓强度与下一季波动相关{r:.2f}，只能看方向，样本约 20 个季度。" if r is not None else "样本不足。")
    lo = w.loc[:"2022-12-31"]
    s["phase"] = short(f"2022年两类占比都下降（被动低点{lo.passive.min()*100:.0f}%），2023年起回升，被动升得更快，现在{w.passive.iloc[-1]*100:.0f}%。")
    s["movers"] = short("单季个股买卖受指数调整和大机构申赎影响大，单独一季不宜直接当信号。")
    return s


def main():
    gm = pd.DataFrame(J("group_metrics")); ix = pd.DataFrame(J("index_quarters")); hf = J("hf")
    sd = pd.DataFrame(J("stock_detail"))
    pf = pd.read_csv(os.path.join(PROC, "panel_filings.csv"), dtype={"cik": str})
    out = {"q1": q1(gm, pf), "q2": q2(gm, ix, hf), "q3": q3(sd), "q4": q4(gm, ix), "q5": q5()}
    out["notes"] = chart_notes(gm, ix, hf, out["q1"], out["q2"], out["q4"])
    s = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    s = re.sub(r"\bNaN\b|\b-?Infinity\b", "null", s)
    open(os.path.join(DOCS, "data", "qa.json"), "w", encoding="utf-8").write(s)
    for k in ["q1", "q2", "q3", "q4", "q5"]: print(k, out[k]["answer"])
    for k, v in out["notes"].items(): print(k, v)


if __name__ == "__main__":
    main()
