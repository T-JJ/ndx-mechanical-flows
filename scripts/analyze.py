"""计算季节性换仓指标，输出网站用 JSON（docs/data/）。
口径：
  存量  ndx_value（组内纳指100持仓市值）、ndx_weight（占组内申报总市值比）、top10_share（前十大集中度）、active_share（与 QQQ 权重的偏离度）
  增量  flow_usd = Σ(股数_t − 股数_{t-1}×拆股比) × 季末价_t，只算 t-1 和 t 都在样本里的机构（平衡样本）
        flow_pct = flow_usd / Σ(股数_{t-1}×拆股比×季末价_t)  → 剔除价格变动后的净增减仓比例
        turnover = Σ|单只个股 flow| / 2 / 期初市值 → 组内纳指篓子的调仓强度
        rotation = Σ|Δ个股在篓子内权重| / 2 → 内部结构换仓（不含整体加减仓）
        breadth = 净加仓机构数占比（按机构算）
  指数  季度收益、下季收益、已实现波动（年化）、季内最大回撤、VXN 均值
"""
import os, sys, json, math
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW, DOCS

OUT = os.path.join(DOCS, "data")
TYPES = ["passive", "active", "quant_mm", "broker_wealth", "institution"]
TYPE_CN = {"passive": "被动指数", "active": "主动管理", "quant_mm": "量化/做市", "broker_wealth": "券商/财富", "institution": "养老/主权/保险", "other": "其他"}
TIERS = ["头部", "中型", "小型", "微型"]
MIN_PERIOD = "2021-06-30"

def qlabel(p):
    return f"{p[:4]}Q{(int(p[5:7]) - 1) // 3 + 1}"

def load():
    pf = pd.read_csv(os.path.join(PROC, "panel_filings.csv"), dtype={"cik": str})
    ph = pd.read_csv(os.path.join(PROC, "panel_holdings.csv.gz"), dtype={"cik": str, "cusip8": str})
    uni = pd.read_csv(os.path.join(PROC, "universe.csv"), dtype={"cusip": str})
    uni["cusip8"] = uni.cusip.str[:8]
    master = pd.read_csv(os.path.join(PROC, "cusip_master.csv"), dtype=str); master["cusip8"] = master.cusip.str[:8]
    qp = pd.read_csv(os.path.join(PROC, "quarter_prices.csv"))
    idx = pd.read_csv(os.path.join(RAW, "market", "index_daily.csv"), parse_dates=["date"]).set_index("date")
    pf = pf[pf.period >= MIN_PERIOD]; ph = ph[ph.period >= MIN_PERIOD]
    return pf, ph, uni, master, qp, idx

def price_table(uni, qp, master):
    """period × cusip8 → 季末价（QQQ 隐含价优先，其次 yfinance），拆股比（季内）"""
    t2c = master.drop_duplicates("ticker").set_index("ticker")["cusip8"]
    # 一个 ticker 可能对应多个 cusip（换 CUSIP），按 cusip_master 的全部映射展开
    m = master[["cusip8", "ticker"]]
    q = qp.merge(m, on="ticker")
    px = pd.concat([uni[["period", "cusip8", "price_qend"]].rename(columns={"price_qend": "px"}),
                    q[["period", "cusip8", "close_qend"]].rename(columns={"close_qend": "px"})]).dropna()
    px = px.drop_duplicates(["period", "cusip8"], keep="first")
    sp = q[["period", "cusip8", "split_in_quarter"]].drop_duplicates(["period", "cusip8"])
    return px, sp

def index_stats(idx, periods):
    rows = []
    d = idx["ndx_close"].dropna()
    lr = np.log(d).diff()
    for i, p in enumerate(periods):
        end = pd.Timestamp(p)
        start = (end - pd.offsets.QuarterEnd(1))
        seg = d[(d.index > start) & (d.index <= end)]
        seglr = lr[(lr.index > start) & (lr.index <= end)]
        nxt_end = end + pd.offsets.QuarterEnd(1)
        nxt = d[(d.index > end) & (d.index <= nxt_end)]
        prev_close = d[d.index <= start].iloc[-1] if (d.index <= start).any() else np.nan
        ret = seg.iloc[-1] / prev_close - 1 if len(seg) and prev_close else np.nan
        nret = nxt.iloc[-1] / seg.iloc[-1] - 1 if len(nxt) and len(seg) else np.nan
        dd = (seg / seg.cummax() - 1).min() if len(seg) else np.nan
        vxn = idx["vxn_close"][(idx.index > start) & (idx.index <= end)]
        rows.append({"period": p, "q": qlabel(p), "ndx_close": float(seg.iloc[-1]) if len(seg) else None,
                     "ret": ret, "next_ret": nret, "rvol": float(seglr.std() * math.sqrt(252)) if len(seglr) > 5 else None,
                     "next_rvol": float(lr[(lr.index > end) & (lr.index <= nxt_end)].std() * math.sqrt(252)) if len(nxt) > 5 else None,
                     "maxdd": dd, "vxn_mean": float(vxn.mean()) if len(vxn) else None, "vxn_end": float(vxn.iloc[-1]) if len(vxn) else None,
                     "next_is_partial": bool(len(nxt) and nxt.index[-1] < nxt_end - pd.Timedelta(days=3))})
    return pd.DataFrame(rows)

def main():
    os.makedirs(OUT, exist_ok=True)
    pf, ph, uni, master, qp, idx = load()
    periods = sorted(pf.period.unique())
    px, sp = price_table(uni, qp, master)
    ph = ph.merge(pf[["cik", "period", "type", "tier", "total_value_usd"]], on=["cik", "period"], how="inner")
    ph = ph.merge(px, on=["period", "cusip8"], how="left")
    # 用市值/股数核对：若某行隐含价与季末价差 >3 倍，视为股数错报，用市值/季末价回推股数
    ph["shares"] = ph.shares.astype(float)
    imp = ph.value_usd / ph.shares.replace(0, np.nan)
    bad = ((imp / ph.px > 3) | (imp / ph.px < 1 / 3)) & ph.px.notna()
    # 股数与市值相差 3 倍以上：要么股数错、要么市值错（几乎都是 ×1000 的笔误）。错的那个一定让头寸显得更大，
    # 所以取两种解释里头寸较小的那个（Wellington 2023Q3 把 ARM 市值多写了 1000 倍，股数是对的；做市商常把股数多写 1000 倍）
    alt_shares = ph.value_usd / ph.px
    use_alt = bad & (alt_shares < ph.shares)
    ph.loc[use_alt, "shares"] = alt_shares[use_alt]
    n_bad = int(bad.sum())
    # 价格缺失（极少，退市股）用市值/股数
    ph["px"] = ph.px.fillna(imp)
    ph["mv"] = ph.shares * ph.px  # 按统一季末价重估的市值（消除申报市值四舍五入/单位噪音）
    # 一致性过滤：某机构某季纳指100持仓重估市值 > 1.3 × 其申报总市值，说明单位/股数仍不可信，整期剔除（含配对）
    chk = ph.groupby(["cik", "period"]).agg(mv=("mv", "sum"), tot=("total_value_usd", "first"))
    badf = chk[(chk.mv > 1.3 * chk.tot) | ~(chk.tot > 0)].index
    n_badf = len(badf)
    ph = ph.set_index(["cik", "period"]).drop(badf, errors="ignore").reset_index()
    pf = pf.set_index(["cik", "period"]).drop(badf, errors="ignore").reset_index()
    print(f"剔除单位不一致的机构·季度 {n_badf:,}")

    # ---- 前后期配对（平衡样本）
    prev_map = {periods[i]: periods[i - 1] for i in range(1, len(periods))}
    ph["prev_period"] = ph.period.map(prev_map)
    key = ["cik", "cusip8"]
    prev = ph[["cik", "period", "cusip8", "shares"]].rename(columns={"period": "prev_period", "shares": "shares_prev"})
    pairs = ph.merge(prev, on=["cik", "prev_period", "cusip8"], how="outer", indicator=False)
    # outer 之后：只在前期出现的持仓（清仓）period 为空，需要补 period/type 信息
    pairs["period"] = pairs.period.fillna(pairs.prev_period.map({v: k for k, v in prev_map.items()}))
    pairs = pairs.dropna(subset=["period"])
    pairs["shares"] = pairs.shares.fillna(0); pairs["shares_prev"] = pairs.shares_prev.fillna(0)
    # 机构在 t 的类型/层级（清仓行从 pf 补）
    pairs = pairs.drop(columns=["type", "tier", "total_value_usd"], errors="ignore").merge(
        pf[["cik", "period", "type", "tier"]], on=["cik", "period"], how="left")
    # 只保留两期都申报的机构
    present = set(zip(pf.cik, pf.period))
    pairs["both"] = [((c, p) in present) and ((c, prev_map.get(p, "")) in present) for c, p in zip(pairs.cik, pairs.period)]
    # 申报口径变化（不是交易）的机构·季度不计流量：data/raw/flow_exclusions.csv（如 Invesco 2025Q4 QQQ 转制后持仓首次并入）
    exf = os.path.join(os.path.dirname(PROC), "raw", "flow_exclusions.csv")
    if os.path.exists(exf):
        ex = pd.read_csv(exf, dtype=str)
        exs = set(zip(ex.cik.str.zfill(10), ex.period))
        drop = [(c, p) in exs for c, p in zip(pairs.cik.astype(str).str.zfill(10), pairs.period)]
        print(f"申报口径变化剔除配对行 {int(sum(drop)):,}（{len(exs)} 个机构·季度）")
        pairs = pairs[~pd.Series(drop, index=pairs.index)]
    pairs = pairs[pairs.both & pairs.type.notna()]
    # 只算期初或期末是纳指100成分股的股票：上市前股份首次出现在 13F（如 2026Q2 SpaceX 早期投资人）、
    # 还没进指数的新股，都不是“对纳指的增减仓”
    mem = set(zip(uni.period, uni.cusip8))
    in_t = [(p, c) in mem for p, c in zip(pairs.period, pairs.cusip8)]
    in_prev = [(prev_map.get(p, ""), c) in mem for p, c in zip(pairs.period, pairs.cusip8)]
    keep = pd.Series(in_t, index=pairs.index) | pd.Series(in_prev, index=pairs.index)
    print(f"非成分股配对行剔除 {int((~keep).sum()):,}")
    pairs = pairs[keep]
    pairs = pairs.merge(sp, on=["period", "cusip8"], how="left")
    pairs["split_in_quarter"] = pairs.split_in_quarter.fillna(1.0)
    pairs = pairs.drop(columns=["px"], errors="ignore").merge(px, on=["period", "cusip8"], how="left")
    pairs["shares_prev_adj"] = pairs.shares_prev * pairs.split_in_quarter
    pairs["flow_usd"] = (pairs.shares - pairs.shares_prev_adj) * pairs.px
    pairs["mv_prev_at_px"] = pairs.shares_prev_adj * pairs.px
    pairs["mv_now"] = pairs.shares * pairs.px
    pairs = pairs.dropna(subset=["px"])
    print(f"持仓行 {len(ph):,}，配对行 {len(pairs):,}，股数错报回推 {n_bad:,}")
    # 机构·季度层面的流量表（诊断与网页机构明细用）
    ff = pairs.groupby(["cik", "period", "type", "tier"], as_index=False).agg(flow_usd=("flow_usd", "sum"), mv_prev=("mv_prev_at_px", "sum"), mv_now=("mv_now", "sum"), n=("cusip8", "size"))
    ff = ff.merge(pf[["cik", "period", "name", "total_value_usd", "scale_how"]], on=["cik", "period"], how="left")
    ff.to_csv(os.path.join(PROC, "filer_flows.csv"), index=False, encoding="utf-8-sig")

    # ---- 组层面指标
    qqqw = uni.set_index(["period", "cusip8"])["qqq_weight"]
    def group_metrics(sub_h, sub_p, p, extra):
        row = dict(period=p, q=qlabel(p), **extra)
        row["n_managers"] = int(sub_h.cik.nunique())
        row["total_value"] = float(sub_h.drop_duplicates("cik").total_value_usd.sum())
        row["ndx_value"] = float(sub_h.mv.sum())
        row["ndx_weight"] = row["ndx_value"] / row["total_value"] if row["total_value"] else None
        by_stock = sub_h.groupby("cusip8")["mv"].sum().sort_values(ascending=False)
        tot = by_stock.sum()
        row["top10_share"] = float(by_stock.head(10).sum() / tot) if tot else None
        if tot:
            w = by_stock / tot
            qw = qqqw.reindex([(p, c) for c in w.index]).values
            qw = np.nan_to_num(qw, nan=0.0)
            row["active_share"] = float(np.abs(w.values - qw).sum() / 2)
        else:
            row["active_share"] = None
        # 增量
        if len(sub_p):
            base = sub_p.mv_prev_at_px.sum()
            row["n_paired"] = int(sub_p.cik.nunique())
            row["flow_usd"] = float(sub_p.flow_usd.sum())
            row["flow_pct"] = float(sub_p.flow_usd.sum() / base) if base else None
            st = sub_p.groupby("cusip8")[["flow_usd", "mv_prev_at_px", "mv_now"]].sum()
            row["turnover"] = float(st.flow_usd.abs().sum() / 2 / base) if base else None
            w0 = st.mv_prev_at_px / st.mv_prev_at_px.sum() if st.mv_prev_at_px.sum() else st.mv_prev_at_px * 0
            w1 = st.mv_now / st.mv_now.sum() if st.mv_now.sum() else st.mv_now * 0
            row["rotation"] = float((w1 - w0).abs().sum() / 2)
            mgr = sub_p.groupby("cik")["flow_usd"].sum()
            row["breadth"] = float((mgr > 0).mean()) if len(mgr) else None
            row["n_new_positions"] = int(((sub_p.shares_prev_adj == 0) & (sub_p.shares > 0)).sum())
            row["n_closed_positions"] = int(((sub_p.shares_prev_adj > 0) & (sub_p.shares == 0)).sum())
        return row

    gm = []
    for p in periods:
        hp, pp = ph[ph.period == p], pairs[pairs.period == p]
        hp = hp[hp.cusip8.isin(set(uni[uni.period == p].cusip8))]  # 存量只算当季成分股
        for t in TYPES:
            ht, pt = hp[hp.type == t], pp[pp.type == t]
            gm.append(group_metrics(ht, pt, p, {"type": t, "tier": "全部"}))
            for tier in TIERS:
                gm.append(group_metrics(ht[ht.tier == tier], pt[pt.tier == tier], p, {"type": t, "tier": tier}))
        gm.append(group_metrics(hp, pp, p, {"type": "all", "tier": "全部"}))
    gm = pd.DataFrame(gm)

    # ---- 指数统计与关系
    ist = index_stats(idx, periods)
    gm = gm.merge(ist[["period", "ret", "next_ret", "rvol", "next_rvol", "maxdd", "vxn_mean"]], on="period", how="left")
    def corr_block(sub):
        out = {}
        for a in ["flow_pct", "turnover", "rotation", "breadth"]:
            for b in ["ret", "next_ret", "rvol", "next_rvol", "maxdd", "vxn_mean"]:
                s = sub[[a, b]].dropna()
                out[f"{a}~{b}"] = {"r": float(s[a].corr(s[b])), "n": int(len(s))} if len(s) >= 6 else None
        return out
    corr = {f"{t}|{tier}": corr_block(gm[(gm.type == t) & (gm.tier == tier)]) for t in TYPES + ["all"] for tier in ["全部"] + TIERS
            if len(gm[(gm.type == t) & (gm.tier == tier)])}

    # ---- 季节性：按日历季度汇总
    gm["cal_q"] = gm.q.str[-2:]
    seas = []
    for (t, tier), sub in gm.groupby(["type", "tier"]):
        for cq, s in sub.groupby("cal_q"):
            s2 = s.dropna(subset=["flow_pct"])
            if not len(s2): continue
            seas.append({"type": t, "tier": tier, "cal_q": cq, "n": int(len(s2)),
                         "flow_pct_mean": float(s2.flow_pct.mean()), "flow_pct_median": float(s2.flow_pct.median()),
                         "flow_pos_share": float((s2.flow_pct > 0).mean()),
                         "turnover_mean": float(s2.turnover.mean()), "rotation_mean": float(s2.rotation.mean()),
                         "breadth_mean": float(s2.breadth.mean()), "ret_mean": float(s2.ret.mean()),
                         "years": [f"{r.period[:4]}:{r.flow_pct:+.3%}" for r in s2.itertuples()]})

    # ---- 个股明细：period × cusip × type
    stock_rows = []
    hold_by = ph.groupby(["period", "cusip8", "type"]).agg(holders=("cik", "nunique"), shares=("shares", "sum"), mv=("mv", "sum")).reset_index()
    pair_by = pairs.groupby(["period", "cusip8", "type"]).agg(flow_usd=("flow_usd", "sum"), base=("mv_prev_at_px", "sum"),
                                                              n_buy=("flow_usd", lambda s: int((s > 0).sum())), n_sell=("flow_usd", lambda s: int((s < 0).sum())),
                                                              n_new=("shares_prev_adj", lambda s: int((s == 0).sum()))).reset_index()
    closed = pairs[(pairs.shares == 0) & (pairs.shares_prev_adj > 0)].groupby(["period", "cusip8", "type"]).size().rename("n_closed").reset_index()
    sd = hold_by.merge(pair_by, on=["period", "cusip8", "type"], how="left").merge(closed, on=["period", "cusip8", "type"], how="left")
    sd["flow_pct"] = sd.flow_usd / sd.base
    sd = sd.merge(uni[["period", "cusip8", "ticker", "name", "qqq_weight", "rank", "price_qend"]], on=["period", "cusip8"], how="left")
    nm = master.set_index("cusip8")[["ticker", "name"]]
    sd["ticker"] = sd.ticker.fillna(sd.cusip8.map(nm.ticker)); sd["name"] = sd.name.fillna(sd.cusip8.map(nm.name))
    sd["in_ndx"] = sd.qqq_weight.notna()
    # 机构持股占流通盘近似：用 QQQ 隐含价 → 全市场持股市值 / 该股市值不可得，这里给“全部机构持股数”供横向比较
    tot_sh = ph.groupby(["period", "cusip8"])["shares"].sum().rename("shares_all_13f").reset_index()
    sd = sd.merge(tot_sh, on=["period", "cusip8"], how="left")

    # ---- 机构明细（每类前 30，最新期）
    last = periods[-1]
    mg_rows = []
    mgr_flow = pairs[pairs.period == last].groupby("cik")["flow_usd"].sum()
    for t in TYPES:
        sub = pf[(pf.period == last) & (pf.type == t)].sort_values("total_value_usd", ascending=False).head(30)
        for r in sub.itertuples():
            mg_rows.append({"type": t, "cik": r.cik, "name": r.name, "tier": r.tier, "total_value": float(r.total_value_usd),
                            "ndx_value": float(r.ndx_value_usd), "ndx_weight": float(r.ndx_value_usd / r.total_value_usd) if r.total_value_usd else None,
                            "n_ndx": int(r.n_ndx), "etf_share": float(r.etf_share) if pd.notna(r.etf_share) else None,
                            "flow_usd": float(mgr_flow.get(r.cik, np.nan)) if r.cik in mgr_flow.index else None,
                            "scale": "千美元" if r.scale == 1000 else "美元"})

    # ---- 被动基金（N-PORT 基金层）
    pfunds = []
    npf = os.path.join(PROC, "nport_holdings.csv")
    if os.path.exists(npf):
        nh = pd.read_csv(npf, dtype={"cusip": str, "period": str})
        nf = pd.read_csv(os.path.join(PROC, "nport_funds.csv"), dtype={"period": str})
        nh = nh[nh.asset_cat == "EC"].copy()
        for c in ["shares", "value_usd", "pct_val"]: nh[c] = pd.to_numeric(nh[c], errors="coerce")
        nh["cusip8"] = nh.cusip.astype(str).str[:8]
        nh["qe"] = pd.to_datetime(nh.period).dt.to_period("Q").dt.end_time.dt.strftime("%Y-%m-%d")  # 财季末不一定是日历季末，归到日历季
        for tk, g in nh.groupby("ticker"):
            info = nf[nf.ticker == tk].set_index("period")
            qs = sorted(g.qe.unique())
            for i, q in enumerate(qs):
                cur = g[g.qe == q].groupby("cusip8").agg(shares=("shares", "sum"), mv=("value_usd", "sum"))
                tot = cur.mv.sum()
                w1 = cur.mv / tot if tot else cur.mv
                row = {"ticker": tk, "period": q, "report_date": g[g.qe == q].period.iloc[0], "n_holdings": int(len(cur)), "equity_value": float(tot)}
                na = pd.to_numeric(info.net_assets, errors="coerce")
                row["net_assets"] = float(na.get(row["report_date"], np.nan)) if row["report_date"] in na.index else None
                row["tier"] = nf[nf.ticker == tk].tier.iloc[0]
                row["fund_name"] = nf[nf.ticker == tk].fund_name.iloc[0]
                if i:
                    prv = g[g.qe == qs[i - 1]].groupby("cusip8").agg(shares=("shares", "sum"), mv=("value_usd", "sum"))
                    both = cur.join(prv, how="outer", lsuffix="", rsuffix="_prev").fillna(0)
                    # 用当前隐含价给前期股数估值（消除价格变动）；拆股用 N-PORT 自身隐含价比识别（比值 ≥ 1.8 且接近整数）
                    pxn = (both.mv / both.shares.replace(0, np.nan))
                    pxp = (both.mv_prev / both.shares_prev.replace(0, np.nan))
                    ratio = (pxp / pxn)
                    split = ratio.where((ratio > 1.8) & ((ratio - ratio.round()).abs() < 0.15), 1.0).fillna(1.0)
                    sp_adj = both.shares_prev * split
                    pxn = pxn.fillna(pxp / split)
                    flow = (both.shares - sp_adj) * pxn
                    base = (sp_adj * pxn).sum()
                    w0 = both.mv_prev / both.mv_prev.sum() if both.mv_prev.sum() else both.mv_prev
                    row["flow_pct"] = float(flow.sum() / base) if base else None
                    row["turnover"] = float(flow.abs().sum() / 2 / base) if base else None
                    row["rotation"] = float((w1.reindex(both.index).fillna(0) - w0).abs().sum() / 2)
                    row["n_added"] = int(((both.shares_prev == 0) & (both.shares > 0)).sum())
                    row["n_removed"] = int(((both.shares_prev > 0) & (both.shares == 0)).sum())
                    row["added"] = [master.set_index("cusip8").ticker.get(c, c) for c in both.index[(both.shares_prev == 0) & (both.shares > 0)]][:12]
                    row["removed"] = [master.set_index("cusip8").ticker.get(c, c) for c in both.index[(both.shares_prev > 0) & (both.shares == 0)]][:12]
                pfunds.append(row)

    # ---- 落盘
    import re as _re
    def dump(name, obj):
        txt = json.dumps(obj, ensure_ascii=False, default=lambda o: None if (isinstance(o, float) and not math.isfinite(o)) else (o.item() if hasattr(o, "item") else str(o)))
        txt = _re.sub(r"(?<=[:\[,\s])(-?Infinity|NaN)(?=[,\]}\s])", "null", txt)  # 零除产生的 inf/nan 不是合法 JSON
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            f.write(txt)
    gm_out = gm.replace({np.nan: None}).to_dict("records")
    dump("group_metrics.json", gm_out)
    dump("seasonality.json", seas)
    dump("index_quarters.json", ist.replace({np.nan: None}).to_dict("records"))
    dump("correlations.json", corr)
    sd = sd.sort_values(["period", "rank"], na_position="last")
    sd = sd.drop(columns=["base", "price_qend"], errors="ignore")
    for c in ["shares", "shares_all_13f", "mv", "flow_usd"]:
        sd[c] = sd[c].round(0)
    for c in ["flow_pct", "qqq_weight"]:
        sd[c] = sd[c].round(5)
    dump("stock_detail.json", sd.replace({np.nan: None}).to_dict("records"))
    dump("managers_top.json", mg_rows)
    dump("passive_funds.json", pfunds)
    counts = pf.groupby(["period", "type", "tier"]).size().reset_index(name="n")
    dump("meta.json", {"periods": periods, "last_period": last, "generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
                       "types": TYPE_CN, "tiers": TIERS, "n_filings": int(len(pf)), "n_holding_rows": int(len(ph)),
                       "counts": counts.replace({np.nan: None}).to_dict("records"),
                       "index_last_date": idx.index.max().strftime("%Y-%m-%d"), "n_bad_share_rows": n_bad, "n_dropped_filer_quarters": n_badf})
    print("group_metrics", len(gm), "stock_detail", len(sd), "passive_funds", len(pfunds))
    show = gm[(gm.tier == "全部") & gm.type.isin(["passive", "active"])].pivot(index="q", columns="type", values="flow_pct")
    print((show * 100).round(2).to_string())

if __name__ == "__main__":
    main()
