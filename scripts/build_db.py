"""把过滤后的 13F 数据合成分析面板，写入 SQLite 与 CSV。
步骤：1) 逐份申报判断市值单位（千美元 / 美元）：用成分股 VALUE/股数 对比季末价；
      2) 同一机构同一报告期去重：原件取最晚，RESTATEMENT 覆盖，NEW HOLDINGS 追加；
      3) 剔除期权（PUTCALL 非空）和非股数（SSHPRNAMTTYPE≠SH）行；
      4) 机构类型 + 按申报总市值分层（头部≥1000亿、中型100–1000亿、小型10–100亿、微型<10亿）。
输出：data/processed/rotation.sqlite（filings / holdings / managers / universe / quarter_prices / index_daily）
      data/processed/panel_holdings.csv.gz   cik, period, cusip8, shares, value_usd
      data/processed/panel_filings.csv       cik, period, name, type, tier, total_value_usd, scale, etf_share, n_ndx
"""
import os, sys, glob, sqlite3
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROC, RAW

TIERS = [(1e11, "头部"), (1e10, "中型"), (1e9, "小型"), (0, "微型")]
def tier_of(v):
    for th, name in TIERS:
        if v >= th:
            return name
    return "微型"

def main():
    files = sorted(glob.glob(os.path.join(PROC, "13f", "*_filings.csv")))
    fil = pd.concat([pd.read_csv(x, dtype=str) for x in files], ignore_index=True)
    hold = pd.concat([pd.read_csv(x.replace("_filings.csv", "_holdings.csv.gz"), dtype=str) for x in files], ignore_index=True)
    print(f"申报 {len(fil):,}，持仓行 {len(hold):,}")
    fil = fil[fil.SUBMISSIONTYPE.isin(["13F-HR", "13F-HR/A"])].copy()
    fil["TABLEVALUETOTAL"] = pd.to_numeric(fil.TABLEVALUETOTAL, errors="coerce")
    fil["TABLEENTRYTOTAL"] = pd.to_numeric(fil.TABLEENTRYTOTAL, errors="coerce")
    fil["n_rows_total"] = pd.to_numeric(fil.n_rows_total, errors="coerce").fillna(0)
    # 数据集里信息表残缺（行数不到封面申报条数一半，如 Norges Bank 2025Q3 只有 1 行）的申报整份剔除
    incomplete = (fil.TABLEENTRYTOTAL > 0) & (fil.n_rows_total < 0.5 * fil.TABLEENTRYTOTAL)
    print(f"信息表残缺剔除 {int(incomplete.sum()):,} 份")
    fil = fil[~incomplete].copy()
    hold["VALUE"] = pd.to_numeric(hold.VALUE, errors="coerce")
    hold["SSHPRNAMT"] = pd.to_numeric(hold.SSHPRNAMT, errors="coerce")
    hold["is_etf"] = hold.is_etf.astype(int)
    hold["PUTCALL"] = hold.PUTCALL.fillna("").str.strip()
    hold = hold.merge(fil[["ACCESSION_NUMBER", "PERIODOFREPORT"]], on="ACCESSION_NUMBER", how="inner")

    # ---- 季末价：优先 QQQ N-PORT 隐含价（按 cusip8），否则 yfinance 季末收盘（按 ticker）
    uni = pd.read_csv(os.path.join(PROC, "universe.csv"), dtype={"cusip": str})
    uni["cusip8"] = uni.cusip.str[:8]
    master = pd.read_csv(os.path.join(PROC, "cusip_master.csv"), dtype=str)
    master["cusip8"] = master.cusip.str[:8]
    qp = pd.read_csv(os.path.join(PROC, "quarter_prices.csv"), dtype={"period": str})
    qp = qp.merge(master[["cusip8", "ticker"]], on="ticker")
    price = uni[["period", "cusip8", "price_qend"]].rename(columns={"price_qend": "px"})
    alt = qp[["period", "cusip8", "close_qend"]].rename(columns={"close_qend": "px"})
    price = pd.concat([price, alt]).drop_duplicates(["period", "cusip8"], keep="first")

    # ---- 单位判断
    stk = hold[(hold.is_etf == 0) & (hold.PUTCALL == "") & (hold.SSHPRNAMTTYPE == "SH") & (hold.SSHPRNAMT > 0)]
    stk = stk.merge(price, left_on=["PERIODOFREPORT", "CUSIP"], right_on=["period", "cusip8"], how="inner")
    stk = stk[stk.px > 0]
    stk["ratio"] = stk.VALUE / stk.SSHPRNAMT / stk.px
    med = stk.groupby("ACCESSION_NUMBER")["ratio"].median()
    def scale_from_ratio(r):
        if 0.0004 <= r <= 0.0025: return 1000.0
        if 0.4 <= r <= 2.5: return 1.0
        return np.nan
    sc = med.map(scale_from_ratio)
    fil["scale"] = fil.ACCESSION_NUMBER.map(sc)
    fil["scale_how"] = np.where(fil.scale.notna(), "price", "date")
    # 没法判断的：2023 年起（报告期 ≥ 2022-12-31）SEC 要求填美元，之前填千美元
    fil["scale"] = fil.scale.fillna(pd.Series(np.where(fil.PERIODOFREPORT >= "2022-12-31", 1.0, 1000.0), index=fil.index))
    # 比例≈0.001 有两种可能：市值按千美元填（T. Rowe），或股数被放大 1000 倍（部分小机构/做市商）。
    # 用总量合理性区分：×1000 后总市值 > 1.5 万亿不可能；> 1000 亿但持仓条数 < 300 也不像真正的巨型机构。
    fil["value_sum_all"] = pd.to_numeric(fil.get("value_sum_all"), errors="coerce")
    fil["n_rows_total"] = pd.to_numeric(fil.get("n_rows_total"), errors="coerce")
    # 只对 2023 年起（默认美元）的申报用这条规则；2022 年前千美元是常态（BlackRock 当时 3.6 万亿是真实的）
    post = fil.PERIODOFREPORT >= "2022-12-31"
    x1000 = fil.value_sum_all * 1000
    implaus = post & (fil.scale == 1000) & ((x1000 > 1.5e12) | ((x1000 > 1e11) & (fil.n_rows_total < 300)))
    fil.loc[implaus, "scale"] = 1.0
    fil.loc[implaus, "scale_how"] = "shares_x1000"
    # 连续性校验：同一机构总市值相对自身各期中位数偏离 >30 倍、且换一个单位后能回到 5 倍以内，则翻转单位
    fil["total_tmp"] = fil.value_sum_all * fil.scale
    # 参照值优先用“按价格判断出单位”的申报的中位数（价格是直接证据）；按价格判断的申报本身不翻转。
    # 否则一家机构若多数期按日期规则判错单位，中位数被带偏，会把正确的期反而翻错（Northwest & Ethical、Tetrad 曾被放大 1000 倍）
    by_price = fil.scale_how == "price"
    base = fil[fil.SUBMISSIONTYPE == "13F-HR"]
    med_price = base[by_price.reindex(base.index, fill_value=False)].groupby("CIK")["total_tmp"].median()
    n_price = base[by_price.reindex(base.index, fill_value=False)].groupby("CIK").size()
    med_all = base.groupby("CIK")["total_tmp"].median()
    med_cik = med_all.copy()
    use_p = n_price[n_price >= 2].index
    med_cik.loc[med_cik.index.isin(use_p)] = med_price.reindex(med_cik.index[med_cik.index.isin(use_p)])
    n_cik = fil.groupby("CIK")["total_tmp"].transform("size")
    ref = fil.CIK.map(med_cik)
    ratio = fil.total_tmp / ref
    flip_up = (ratio < 1 / 30) & (ratio * 1000 < 5) & (ratio * 1000 > 0.2) & (n_cik >= 3) & ~by_price
    flip_dn = (ratio > 30) & (ratio / 1000 > 0.2) & (ratio / 1000 < 5) & (n_cik >= 3) & ~by_price
    fil.loc[flip_up, "scale"] = fil.loc[flip_up, "scale"] * 1000
    fil.loc[flip_dn, "scale"] = fil.loc[flip_dn, "scale"] / 1000
    fil.loc[flip_up | flip_dn, "scale_how"] = "continuity"
    dbg = os.environ.get("DEBUG_NAME")
    if dbg:
        m = fil.FILINGMANAGER_NAME.str.contains(dbg, case=False, na=False)
        print(pd.DataFrame({"period": fil.PERIODOFREPORT[m], "sum": fil.value_sum_all[m], "scale": fil.scale[m], "tot": fil.total_tmp[m], "ref": ref[m], "ratio": ratio[m], "n": n_cik[m], "up": flip_up[m], "dn": flip_dn[m]}).to_string())
    fil["total_tmp"] = fil.value_sum_all * fil.scale
    ratio2 = fil.total_tmp / ref
    still_off = ((ratio2 > 30) | (ratio2 < 1 / 30)) & (n_cik >= 3) & ref.notna() & (ref > 0) & ~by_price
    fil.loc[still_off, "scale_how"] = "inconsistent"
    print(f"与自身历史偏离 >30 倍且无法用单位解释，剔除 {int(still_off.sum()):,} 份")
    fil = fil[~still_off].drop(columns=["total_tmp"])
    print(f"疑似股数×1000 的申报 {int(implaus.sum()):,}；按连续性翻转单位 {int((flip_up | flip_dn).sum()):,}（上调 {int(flip_up.sum())}，下调 {int(flip_dn.sum())}）")
    amb = med[sc.isna()]
    print(f"单位判断：按价格 {int((fil.scale_how=='price').sum()):,}，按日期 {int((fil.scale_how=='date').sum()):,}，"
          f"价格比例异常（既不像美元也不像千美元）{len(amb):,}")
    print("  千美元申报占比（按期）:")
    print((fil.assign(k=fil.scale == 1000).groupby("PERIODOFREPORT")["k"].mean().round(3)).to_string())

    # ---- 去重：同一 CIK + 报告期
    fil = fil.sort_values(["CIK", "PERIODOFREPORT", "FILING_DATE", "ACCESSION_NUMBER"])
    keep_acc, append_acc = [], []
    for (cik, per), g in fil.groupby(["CIK", "PERIODOFREPORT"], sort=False):
        orig = g[g.SUBMISSIONTYPE == "13F-HR"]
        amend = g[g.SUBMISSIONTYPE == "13F-HR/A"]
        # 标为 NEW HOLDINGS 但行数达到原件一半以上的修正件，实际是整表重报（FMR、JPMorgan、Morgan Stanley 都这样），按 RESTATEMENT 处理
        ref_rows = orig.n_rows_total.max() if len(orig) else amend.n_rows_total.max()
        full = amend.n_rows_total >= 0.5 * max(ref_rows, 1)
        rest = amend[(amend.AMENDMENTTYPE == "RESTATEMENT") | ((amend.AMENDMENTTYPE == "NEW HOLDINGS") & full)]
        newh = amend[(amend.AMENDMENTTYPE == "NEW HOLDINGS") & ~full]
        other_amend = g[(g.SUBMISSIONTYPE == "13F-HR/A") & ~g.AMENDMENTTYPE.isin(["RESTATEMENT", "NEW HOLDINGS"])]
        base = None
        if len(orig): base = orig.iloc[-1]
        if len(rest):
            r = rest.iloc[-1]
            if base is None or r.FILING_DATE >= base.FILING_DATE: base = r
        if base is None and len(other_amend): base = other_amend.iloc[-1]
        if base is None and len(newh): base = newh.iloc[-1]; newh = newh.iloc[:-1]
        keep_acc.append(base.ACCESSION_NUMBER)
        append_acc += [a for a, d in zip(newh.ACCESSION_NUMBER, newh.FILING_DATE) if d >= base.FILING_DATE]
    base_set, app_set = set(keep_acc), set(append_acc)
    fil["role"] = np.where(fil.ACCESSION_NUMBER.isin(base_set), "base", np.where(fil.ACCESSION_NUMBER.isin(app_set), "append", "drop"))
    print("去重：", fil.role.value_counts().to_dict())
    used = fil[fil.role != "drop"]
    hold = hold[hold.ACCESSION_NUMBER.isin(set(used.ACCESSION_NUMBER))]
    hold = hold.merge(used[["ACCESSION_NUMBER", "CIK", "scale"]], on="ACCESSION_NUMBER")
    hold["value_usd"] = hold.VALUE * hold.scale

    # ---- 机构面板
    used = fil[fil.role != "drop"]
    pf = used[used.role == "base"][["CIK", "PERIODOFREPORT", "FILINGMANAGER_NAME", "FILING_DATE", "TABLEVALUETOTAL", "value_sum_all", "n_rows_total", "scale", "scale_how", "TABLEENTRYTOTAL", "ACCESSION_NUMBER"]].copy()
    pf = pf.rename(columns={"CIK": "cik", "PERIODOFREPORT": "period", "FILINGMANAGER_NAME": "name", "FILING_DATE": "filed"})
    # 总市值 = 全表明细合计 × 单位；封面 TABLEVALUETOTAL 只作参考（部分机构封面填美元、明细填千美元）
    pf["total_value_usd"] = (pf.value_sum_all * pf.scale).fillna(pf.TABLEVALUETOTAL * pf.scale).fillna(0)
    pf["cover_total_usd"] = pf.TABLEVALUETOTAL
    etf_val = hold[hold.is_etf == 1].groupby(["CIK", "PERIODOFREPORT"])["value_usd"].sum()
    pf["etf_value_usd"] = [etf_val.get((c, p), 0.0) for c, p in zip(pf.cik, pf.period)]
    pf["etf_share"] = np.where(pf.total_value_usd > 0, pf.etf_value_usd / pf.total_value_usd, np.nan)
    mg = pd.read_csv(os.path.join(PROC, "managers.csv"), dtype=str)
    pf = pf.merge(mg[["cik", "type"]], on="cik", how="left")
    pf["type"] = pf["type"].fillna("active")
    # 配置型去噪：主要买 ETF 的“主动(未核)”机构归为 broker_wealth
    pf.loc[(pf.type == "active") & (pf.etf_share > 0.3), "type"] = "broker_wealth"
    pf["tier"] = pf.total_value_usd.map(tier_of)

    # ---- 个股持仓面板（仅股票、无期权）
    st = hold[(hold.is_etf == 0) & (hold.PUTCALL == "") & (hold.SSHPRNAMTTYPE == "SH")]
    panel = st.groupby(["CIK", "PERIODOFREPORT", "CUSIP"], as_index=False).agg(shares=("SSHPRNAMT", "sum"), value_usd=("value_usd", "sum"))
    panel = panel.rename(columns={"CIK": "cik", "PERIODOFREPORT": "period", "CUSIP": "cusip8"})
    n_ndx = panel.groupby(["cik", "period"]).size()
    pf["n_ndx"] = [n_ndx.get((c, p), 0) for c, p in zip(pf.cik, pf.period)]
    ndx_val = panel.groupby(["cik", "period"])["value_usd"].sum()
    pf["ndx_value_usd"] = [ndx_val.get((c, p), 0.0) for c, p in zip(pf.cik, pf.period)]
    # 期权头寸规模（用于量化/做市噪音标记）
    opt = hold[hold.PUTCALL != ""].groupby(["CIK", "PERIODOFREPORT"])["value_usd"].sum()
    pf["ndx_option_value_usd"] = [opt.get((c, p), 0.0) for c, p in zip(pf.cik, pf.period)]

    print(f"机构×季度 {len(pf):,}，个股持仓面板 {len(panel):,} 行")
    print(pf.groupby("period").size().to_string())
    print(pf.groupby(["type", "tier"]).size().unstack(fill_value=0))

    # ---- 落盘
    panel.to_csv(os.path.join(PROC, "panel_holdings.csv.gz"), index=False, compression="gzip")
    pf.to_csv(os.path.join(PROC, "panel_filings.csv"), index=False, encoding="utf-8-sig")
    db = os.path.join(PROC, "rotation.sqlite")
    if os.path.exists(db): os.remove(db)
    con = sqlite3.connect(db)
    pf.to_sql("filings", con, index=False); panel.to_sql("holdings", con, index=False)
    mg.to_sql("managers", con, index=False); uni.to_sql("universe", con, index=False)
    qp.to_sql("quarter_prices", con, index=False); master.to_sql("cusip_master", con, index=False)
    pd.read_csv(os.path.join(RAW, "market", "index_daily.csv")).to_sql("index_daily", con, index=False)
    con.execute("CREATE INDEX ix_h ON holdings(period, cusip8)"); con.execute("CREATE INDEX ix_f ON filings(period, type, tier)")
    con.commit(); con.close()
    print("写入", db)

if __name__ == "__main__":
    main()
