"""高频数据建库与清洗：data/raw/hf/*、N-PORT 月度申赎、行情 → rotation.sqlite 的 hf_* 表 + data/processed/hf/*.csv
表：
  hf_cftc              CFTC TFF 纳指100期货，E-mini 等价合约数（E-mini + 微型/10 + 全尺寸×5），按报告日
  hf_lev_etf_daily     ProShares 纳指杠杆/反向 ETF 日度 NAV、份额、规模、净申赎（美元、折算纳指敞口）
  hf_ici               ICI 周度/月度基金流量（长表），共同基金 mf、合计 combined、推算 etf = combined − mf
  hf_fund_monthly_flow N-PORT 里 10 只纳指100基金的月度申购/赎回（Part B），净流量占净资产比
  hf_market_daily      ^NDX、^VXN、QQQ 日线（2010 起）+ 成分股合计成交额（2019 起）
  hf_events            指数调仓日、年度重构、特别再平衡、季末最后交易日、罗素重构日
  hf_clean_log         清洗时剔除/标记的记录
用法：python -I scripts/build_hf_db.py
"""
import os, sys, glob, re, zipfile, sqlite3, datetime as dt
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import RAW, PROC

HF = os.path.join(RAW, "hf")
OUT = os.path.join(PROC, "hf")
DB = os.path.join(PROC, "rotation.sqlite")
os.makedirs(OUT, exist_ok=True)
LOG = []


def log(table, key, rule, detail=""):
    LOG.append({"table": table, "key": str(key), "rule": rule, "detail": str(detail)[:200]})


# ---------------------------------------------------------------- CFTC
def build_cftc():
    fr = []
    for f in sorted(glob.glob(os.path.join(HF, "cftc", "fut_fin_txt_*.zip"))):
        z = zipfile.ZipFile(f)
        d = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
        d = d[d["CFTC_Contract_Market_Code"].astype(str).str.strip().isin(["209742", "209747", "20974+"])]
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d["code"] = d["CFTC_Contract_Market_Code"].astype(str).str.strip()
    # 2010–2012 文件的日期列名不同，统一用 YYMMDD 列
    d["report_date"] = pd.to_datetime(d["As_of_Date_In_Form_YYMMDD"].astype(int).astype(str).str.zfill(6), format="%y%m%d").dt.strftime("%Y-%m-%d")
    cols = {"Open_Interest_All": "oi",
            "Dealer_Positions_Long_All": "dealer_long", "Dealer_Positions_Short_All": "dealer_short", "Dealer_Positions_Spread_All": "dealer_spread",
            "Asset_Mgr_Positions_Long_All": "am_long", "Asset_Mgr_Positions_Short_All": "am_short", "Asset_Mgr_Positions_Spread_All": "am_spread",
            "Lev_Money_Positions_Long_All": "lev_long", "Lev_Money_Positions_Short_All": "lev_short", "Lev_Money_Positions_Spread_All": "lev_spread",
            "Other_Rept_Positions_Long_All": "other_long", "Other_Rept_Positions_Short_All": "other_short", "Other_Rept_Positions_Spread_All": "other_spread",
            "NonRept_Positions_Long_All": "nonrept_long", "NonRept_Positions_Short_All": "nonrept_short",
            "Tot_Rept_Positions_Long_All": "rept_long"}
    d = d.rename(columns=cols)[["report_date", "code"] + list(cols.values())].copy()
    for c in cols.values():
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # 清洗 1：同一报告日同一合约重复 → 保留最后一条
    dup = d.duplicated(["report_date", "code"], keep="last")
    for _, r in d[dup].iterrows():
        log("hf_cftc", f"{r.report_date}/{r.code}", "重复记录剔除")
    d = d[~dup]
    # 清洗 2：持仓恒等式 报告头寸多头 + 非报告多头 = 总持仓（允许差 2）
    bad = (d.rept_long + d.nonrept_long - d.oi).abs() > 2
    for _, r in d[bad].iterrows():
        log("hf_cftc", f"{r.report_date}/{r.code}", "持仓恒等式不成立剔除", f"oi={r.oi}")
    d = d[~bad]
    # 口径：E-mini 等价合约数（$20×指数）= E-mini + 微型/10 + 全尺寸×5，按交易者类别逐项相加。
    # 不直接用 CFTC 的“合并”行：它的单位 2020 年前是全尺寸合约且不含微型，近年改成 E-mini 单位并含微型，前后不可比。
    # 例外：2016 年前全尺寸合约当周未单列时，用“合并×5”（那时合并 = 全尺寸 + E-mini/5，单位为全尺寸）。
    num = list(cols.values())
    by = {c: d[d.code == c].set_index("report_date")[num] for c in ["209742", "209747", "209741", "20974+"]}
    idx = by["209742"].index
    eq = by["209742"].copy()
    eq = eq + by["209747"].reindex(idx).fillna(0) / 10.0
    full = by["209741"].reindex(idx)
    eq = eq + full.fillna(0) * 5
    use_cons = full.isna().all(axis=1) & (idx < "2016-01-01") & by["20974+"].reindex(idx).notna().all(axis=1)
    eq.loc[use_cons] = by["20974+"].reindex(idx).loc[use_cons] * 5
    eq["source"] = np.where(use_cons, "合并×5", "分项相加")
    print(f"CFTC：{int(use_cons.sum())} 周用“合并×5”补（2016 年前全尺寸合约未单列的周）")
    # 连续性检查：总持仓周环比变化 >60% 记日志（换月周价差头寸会放大，属正常）
    jump = eq.oi.pct_change().abs() > 0.6
    for k in eq.index[jump]:
        log("hf_cftc", k, "总持仓周环比>60%（核对）", f"oi={eq.oi[k]:.0f}")
    for g in ["dealer", "am", "lev", "other", "nonrept"]:
        eq[f"{g}_net"] = eq[f"{g}_long"] - eq[f"{g}_short"]
        eq[f"{g}_net_pct_oi"] = eq[f"{g}_net"] / eq["oi"]
    eq = eq.reset_index().sort_values("report_date")
    # 换月周标记：3/6/9/12 月第三个周五前 10 天内的报告日（价差头寸激增，净头寸可读但总持仓失真）
    def third_friday(y, m):
        d0 = dt.date(y, m, 15)
        return d0 + dt.timedelta(days=(4 - d0.weekday()) % 7)
    def is_roll(s):
        t = dt.date.fromisoformat(s)
        if t.month not in (3, 6, 9, 12):
            return 0
        tf = third_friday(t.year, t.month)
        return int(0 <= (tf - t).days <= 10)
    eq["is_roll_week"] = eq.report_date.map(is_roll)
    print(f"CFTC：{len(eq)} 个报告日，{eq.report_date.min()} → {eq.report_date.max()}")
    return eq


# ---------------------------------------------------------------- ProShares
LEVERAGE = {"TQQQ": 3, "QLD": 2, "SQQQ": -3, "QID": -2, "PSQ": -1}
def build_lev_etf():
    fr = []
    for t, lev in LEVERAGE.items():
        p = os.path.join(HF, "proshares", f"{t}.csv")
        if not os.path.exists(p):
            print(f"ProShares {t}: 无文件"); continue
        d = pd.read_csv(p)
        d = d.rename(columns={"Date": "date", "NAV": "nav", "NAV Change (%)": "nav_chg_pct",
                              "Shares Outstanding (000)": "shares_k", "Assets Under Management": "aum"})
        d["date"] = pd.to_datetime(d["date"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
        d["ticker"] = t; d["leverage"] = lev
        d = d[["date", "ticker", "leverage", "nav", "nav_chg_pct", "shares_k", "aum"]].sort_values("date")
        # 清洗 1：重复日期保留最后；NAV/份额 ≤0 剔除；2010 年上半年为成立初期种子资金，剔除 2010-07 前
        dup = d.duplicated("date", keep="last")
        for _, r in d[dup].iterrows(): log("hf_lev_etf_daily", f"{t}/{r.date}", "重复日期剔除")
        d = d[~dup]
        bad = ~((d.nav > 0) & (d.shares_k > 0) & (d.aum > 0))
        for _, r in d[bad].iterrows(): log("hf_lev_etf_daily", f"{t}/{r.date}", "NAV/份额/规模非正剔除")
        d = d[~bad]
        d = d[d.date >= "2010-07-01"]
        # 清洗 2：规模以官方“Assets Under Management”为准。早期 SQQQ 等反向基金经多次合股，NAV 已按合股回溯调整、
        # 份额列却未同步，NAV × 份额 会算错；只在规模缺失时才用 NAV × 份额 补
        calc = d.nav * d.shares_k * 1000
        off = ((d.aum - calc) / calc).abs() > 0.02
        if off.any():
            log("hf_lev_etf_daily", f"{t}", "规模与NAV×份额不符（保留官方规模）", f"{int(off.sum())} 日，{d.date[off].min()}→{d.date[off].max()}")
        # 净申赎（美元）= 规模_t − 规模_{t-1} × (1 + 当日 NAV 涨跌)；拆股已由官方调整，NAV 涨跌列不受影响
        d["flow_usd"] = d.aum - d.aum.shift(1) * (1 + d.nav_chg_pct / 100)
        d["flow_pct_aum"] = d.flow_usd / d.aum.shift(1)
        # 清洗 3：单日 |净申赎| > 25% 规模，视为数据错误（如 NAV 涨跌列缺失），置空
        bad = d.flow_pct_aum.abs() > 0.25
        for _, r in d[bad].iterrows(): log("hf_lev_etf_daily", f"{t}/{r.date}", "单日净申赎>25%规模置空", f"{r.flow_pct_aum:.1%}")
        d.loc[bad, ["flow_usd", "flow_pct_aum"]] = np.nan
        # 折算成对纳指的名义敞口需求：杠杆倍数 × 净申赎
        d["flow_ndx_exposure"] = d.flow_usd * lev
        fr.append(d)
        print(f"ProShares {t}: {len(d)} 日，{d.date.min()} → {d.date.max()}，规模 {d.aum.iloc[-1]/1e8:.0f} 亿美元")
    return pd.concat(fr, ignore_index=True)


# ---------------------------------------------------------------- ICI
COMBINED_COLS = {1: "total", 3: "equity_total", 5: "equity_domestic", 7: "equity_world", 9: "hybrid",
                 11: "bond_total", 13: "bond_taxable", 15: "bond_muni", 17: "commodity"}
MF_COLS = {1: "total", 3: "equity_total", 5: "equity_domestic", 7: "dom_large", 9: "dom_mid", 11: "dom_small",
           13: "dom_multi", 15: "dom_other", 17: "equity_world", 19: "world_developed", 21: "world_emerging",
           23: "hybrid", 25: "bond_total", 27: "bond_taxable", 39: "bond_muni"}

def parse_ici(path, series, colmap, fetched_on):
    d = pd.ExcelFile(path).parse(0, header=None)
    rows = []
    freq = None
    for i in range(len(d)):
        v = str(d.iloc[i, 0]).strip()
        if re.match(r"(?i)^monthly", v): freq = "M"; continue
        if re.match(r"(?i)^estimated weekly|^weekly", v): freq = "W"; continue
        if re.match(r"\d{1,2}/\d{1,2}/\d{4}$", v) and freq:
            date = pd.to_datetime(v, format="%m/%d/%Y")
            for c, cat in colmap.items():
                x = pd.to_numeric(d.iloc[i, c], errors="coerce")
                if pd.notna(x):
                    rows.append({"date": date.strftime("%Y-%m-%d"), "freq": freq, "series": series, "category": cat,
                                 "value_musd": float(x), "release_file": os.path.basename(path), "fetched_on": fetched_on})
    return pd.DataFrame(rows)

def build_ici(con):
    today = dt.date.today().isoformat()
    new = []
    for f in sorted(glob.glob(os.path.join(HF, "ici", "combined_flows_data_*.xls"))):
        new.append(parse_ici(f, "combined", COMBINED_COLS, today))
    for f in sorted(glob.glob(os.path.join(HF, "ici", "flows_data_*.xls"))):
        new.append(parse_ici(f, "mf", MF_COLS, today))
    new = pd.concat(new, ignore_index=True) if new else pd.DataFrame()
    # 与库里已有的累积合并：ICI 公开文件只保留近 2–3 年月度和近 8 周周度，所以本地库逐周累积；同键以最新抓取覆盖（ICI 会修订）
    # 累积来源用进 git 的 csv（云端每周运行时 sqlite 不保留）
    oldp = os.path.join(OUT, "hf_ici.csv")
    old = pd.read_csv(oldp) if os.path.exists(oldp) else pd.DataFrame(columns=new.columns)
    old = old[old.series.isin(["combined", "mf"])].drop(columns=["flag"], errors="ignore")
    allr = pd.concat([old, new], ignore_index=True)
    allr = allr.sort_values("fetched_on").drop_duplicates(["date", "freq", "series", "category"], keep="last")
    # 推算 ETF = 合计 − 共同基金（同日同类别都有时）
    c = allr[allr.series == "combined"].set_index(["date", "freq", "category"]).value_musd
    m = allr[allr.series == "mf"].set_index(["date", "freq", "category"]).value_musd
    e = (c - m).dropna().reset_index(); e["series"] = "etf"; e["release_file"] = "derived"; e["fetched_on"] = today
    allr = pd.concat([allr, e], ignore_index=True).sort_values(["series", "freq", "category", "date"])
    # 清洗：极端值标记。同一序列、同一频率内：样本 ≥ 12 时 |值 − 中位数| > 12 × MAD；或 |值| > 10 × |值| 的中位数（样本 ≥ 5）
    # → 标记“疑似重分类”。典型如 2025-07 月度、2026-10-14 当周共同基金“流出”3500–5000 亿美元：
    # 是份额类别转换、基金转 ETF 等统计重分类，不是真实赎回。分析时剔除被标记的记录
    allr["flag"] = ""
    for (sr, fq, cat), g in allr.groupby(["series", "freq", "category"]):
        v = g.value_musd
        if len(g) < 5: continue
        med = v.median(); mad = (v - med).abs().median(); amed = v.abs().median()
        bad = pd.Series(False, index=g.index)
        if len(g) >= 12 and mad > 0:
            bad |= (v - med).abs() > 12 * mad
        if amed > 0:
            bad |= v.abs() > 10 * amed
        for idx in g.index[bad]:
            allr.loc[idx, "flag"] = "极端值(疑似重分类)"
            log("hf_ici", f"{allr.date[idx]}/{fq}/{sr}/{cat}", "极端值标记", f"{allr.value_musd[idx]:.0f} vs 中位 {med:.0f}")
    print(f"ICI：{len(allr)} 条；月度 {allr[allr.freq=='M'].date.min()} → {allr[allr.freq=='M'].date.max()}，"
          f"周度 {allr[allr.freq=='W'].date.nunique()} 周（{allr[allr.freq=='W'].date.min()} → {allr[allr.freq=='W'].date.max()}）")
    return allr


# ---------------------------------------------------------------- N-PORT 月度申赎
NS = {"n": "http://www.sec.gov/edgar/nport"}
def build_fund_flows():
    funds = pd.read_csv(os.path.join(RAW, "nport", "funds.csv"), dtype=str)
    rows = []
    for _, f in funds.iterrows():
        for p in sorted(glob.glob(os.path.join(RAW, "nport", f.ticker, "*.xml"))):
            period = os.path.basename(p)[:-4]
            try:
                root = ET.parse(p).getroot()
            except ET.ParseError:
                log("hf_fund_monthly_flow", f"{f.ticker}/{period}", "XML 解析失败"); continue
            fi = root.find(".//n:fundInfo", NS)
            if fi is None: continue
            na = pd.to_numeric(fi.findtext("n:netAssets", default="", namespaces=NS), errors="coerce")
            rt = fi.find(".//n:monthlyTotReturns/n:monthlyTotReturn", NS)
            pe = pd.Timestamp(period)
            months = [(pe - pd.offsets.MonthEnd(2)), (pe - pd.offsets.MonthEnd(1)), pe]  # mon1 最早，mon3 = 报告月
            for k, me in zip((1, 2, 3), months):
                fl = fi.find(f"n:mon{k}Flow", NS)
                if fl is None: continue
                s, r, rd = (pd.to_numeric(fl.get(a), errors="coerce") for a in ("sales", "reinvestment", "redemption"))
                rtn = pd.to_numeric(rt.get(f"rtn{k}"), errors="coerce") / 100 if rt is not None else np.nan
                rows.append({"month_end": me.strftime("%Y-%m-%d"), "ticker": f.ticker, "fund_name": f.fund_name, "tier": f.tier,
                             "period": period, "sales": s, "reinvestment": r, "redemption": rd,
                             "net_flow": (s if pd.notna(s) else 0) + (r if pd.notna(r) else 0) - (rd if pd.notna(rd) else 0),
                             "fund_return": rtn, "net_assets_qend": na})
    d = pd.DataFrame(rows)
    # 清洗 1：同一基金同一月被多份报告覆盖（修正件）→ 保留报告期最晚
    dup = d.duplicated(["ticker", "month_end"], keep="last")
    for _, r in d[dup].iterrows(): log("hf_fund_monthly_flow", f"{r.ticker}/{r.month_end}", "重复月份剔除（修正件）")
    d = d[~dup].sort_values(["ticker", "month_end"]).reset_index(drop=True)
    # 期初净资产 ≈ 上季末净资产；月度净流量占比用上季末净资产做分母
    # 上季末净资产：按“报告期 − 3 个月”精确匹配（缺一季时不能简单 shift）
    qa = d.drop_duplicates(["ticker", "period"]).set_index(["ticker", "period"]).net_assets_qend
    prev_p = (pd.to_datetime(d.period) - pd.offsets.MonthEnd(3)).dt.strftime("%Y-%m-%d")
    prev = pd.Series([qa.get((t, p0), np.nan) for t, p0 in zip(d.ticker, prev_p)], index=d.index)
    d["net_assets_prev_q"] = prev
    d["net_flow_pct"] = d.net_flow / prev
    # 清洗 2：季度一致性：季末净资产 ≈ 上季末净资产 × (1+三个月收益) + 三个月净流量。
    # 偏差 > 10% 时，逐月试着去掉一个月：去掉后偏差 < 5% → 该月净流量判为申报错误、置空；否则整季三个月都标记不可用
    d["flag"] = ""
    for (t, p), g in d.groupby(["ticker", "period"]):
        if len(g) < 3 or g.fund_return.isna().any(): continue
        na0 = prev.loc[g.index[0]]
        if pd.isna(na0) or na0 <= 0: continue
        grow = na0 * float(np.prod(1 + g.fund_return.values))
        end = g.net_assets_qend.iloc[-1]
        gap = (end - grow - g.net_flow.sum()) / end
        if abs(gap) <= 0.10: continue
        fixed = False
        for i in g.index:
            gap_i = (end - grow - g.net_flow.drop(i).sum()) / end
            if abs(gap_i) < 0.05:
                log("hf_fund_monthly_flow", f"{t}/{d.month_end[i]}", "单月申赎申报错误置空", f"季度偏差 {gap:+.1%}，去掉该月后 {gap_i:+.1%}，原净流量 {d.net_flow[i]/1e9:.1f}B")
                d.loc[i, ["net_flow", "net_flow_pct"]] = np.nan
                d.loc[i, "flag"] = "申报错误置空"
                fixed = True; break
        if not fixed:
            d.loc[g.index, "flag"] = f"季度净资产对不上({gap:+.0%})"
            log("hf_fund_monthly_flow", f"{t}/{p}", "季度一致性不通过（整季标记）", f"gap={gap:+.1%}")
    # 清洗 3：单月 |净流量| > 40% 上季末净资产 → 标记
    big = d.net_flow_pct.abs() > 0.4
    d.loc[big & (d.flag == ""), "flag"] = "单月净流量>40%"
    for _, r in d[big].iterrows(): log("hf_fund_monthly_flow", f"{r.ticker}/{r.month_end}", "单月净流量>40%标记", f"{r.net_flow_pct:+.1%}")
    print(f"N-PORT 月度申赎：{d.ticker.nunique()} 只基金 {len(d)} 个月，{d.month_end.min()} → {d.month_end.max()}，标记 {int((d.flag!='').sum())} 条")
    return d


# ---------------------------------------------------------------- 行情与事件
def build_market():
    import yfinance as yf
    p = os.path.join(HF, "market_daily.csv")
    need = True
    if os.path.exists(p):
        old = pd.read_csv(p, parse_dates=["date"])
        need = (dt.date.today() - old.date.max().date()).days > 0
    if need:
        idx = yf.download(["^NDX", "^VXN"], start="2010-01-01", auto_adjust=False, progress=False, threads=True)
        qqq = yf.download("QQQ", start="2010-01-01", auto_adjust=False, progress=False)
        if isinstance(qqq.columns, pd.MultiIndex): qqq.columns = qqq.columns.get_level_values(0)
        m = pd.DataFrame({"ndx_close": idx["Close"]["^NDX"], "vxn_close": idx["Close"]["^VXN"],
                          "qqq_close": qqq["Close"], "qqq_volume": qqq["Volume"]}).dropna(subset=["ndx_close"])
        m.index.name = "date"; m = m.reset_index()
        if m.qqq_close.notna().sum() > 1000:
            m.to_csv(p, index=False)
        else:
            print("警告：QQQ 日线为空，沿用旧文件"); m = old if os.path.exists(p) else m
    else:
        m = old
    m["date"] = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d")
    m = m.sort_values("date").drop_duplicates("date")
    m["ndx_ret"] = m.ndx_close.pct_change()
    m["qqq_dollar_vol"] = m.qqq_close * m.qqq_volume
    # 成分股合计成交额（2019 起，按当季 QQQ 成分；用 fetch_market 的日成交量 × 收盘价）
    vp, cp = os.path.join(RAW, "market", "stock_volume_daily.csv"), os.path.join(RAW, "market", "stock_close_daily.csv")
    if os.path.exists(vp) and os.path.exists(cp):
        v = pd.read_csv(vp, index_col=0, parse_dates=True); c = pd.read_csv(cp, index_col=0, parse_dates=True)
        dv = (v * c.reindex_like(v)).sum(axis=1, min_count=50)
        dv.index = dv.index.strftime("%Y-%m-%d")
        m["cons_dollar_vol"] = m.date.map(dv)
    else:
        m["cons_dollar_vol"] = np.nan
    print(f"行情：{len(m)} 日，{m.date.min()} → {m.date.max()}，成分股成交额有值 {int(m.cons_dollar_vol.notna().sum())} 日")
    return m

def build_events(market):
    days = pd.to_datetime(market.date.values)
    def last_trading_on_or_before(d):
        d = pd.Timestamp(d); s = days[days <= d]
        return s[-1].strftime("%Y-%m-%d") if len(s) else None
    def third_friday(y, m):
        d0 = dt.date(y, m, 15); return d0 + dt.timedelta(days=(4 - d0.weekday()) % 7)
    def last_friday(y, m):
        d0 = dt.date(y, m, 28) if m != 6 else dt.date(y, 6, 30)
        while d0.weekday() != 4: d0 -= dt.timedelta(days=1)
        return d0
    ev = []
    y0, y1 = days.min().year, days.max().year
    for y in range(y0, y1 + 1):
        for mth in (3, 6, 9, 12):
            d = last_trading_on_or_before(third_friday(y, mth))
            if d and pd.Timestamp(d) <= days.max():
                ev.append({"date": d, "event_type": "annual_recon" if mth == 12 else "rebalance_q",
                           "label": "纳指100年度重构（兼季度调仓、期权到期）" if mth == 12 else "纳指100季度调仓日（兼标普调仓、期权到期）"})
        for mth in (3, 6, 9, 12):
            qe = pd.Timestamp(dt.date(y, mth, 1)) + pd.offsets.MonthEnd(0)
            d = last_trading_on_or_before(qe)
            if d and pd.Timestamp(d) <= days.max() and pd.Timestamp(d).month == mth:
                ev.append({"date": d, "event_type": "quarter_end", "label": "季末最后交易日"})
        d = last_trading_on_or_before(last_friday(y, 6))
        if d and pd.Timestamp(d) <= days.max():
            ev.append({"date": d, "event_type": "russell_recon", "label": "罗素指数年度重构日（干扰项）"})
    sp = last_trading_on_or_before("2023-07-21")
    ev.append({"date": sp, "event_type": "special_rebalance", "label": "纳指100特别再平衡（2023-07-24 生效，前一交易日换仓）"})
    e = pd.DataFrame(ev).dropna().drop_duplicates(["date", "event_type"]).sort_values(["date", "event_type"])
    print(f"事件：{len(e)} 条，{e.event_type.value_counts().to_dict()}")
    return e


def main():
    con = sqlite3.connect(DB)
    cftc = build_cftc()
    lev = build_lev_etf()
    ici = build_ici(con)
    ff = build_fund_flows()
    mk = build_market()
    ev = build_events(mk)
    lg = pd.DataFrame(LOG) if LOG else pd.DataFrame(columns=["table", "key", "rule", "detail"])
    for name, df in [("hf_cftc", cftc), ("hf_lev_etf_daily", lev), ("hf_ici", ici), ("hf_fund_monthly_flow", ff),
                     ("hf_market_daily", mk), ("hf_events", ev), ("hf_clean_log", lg)]:
        df.to_sql(name, con, if_exists="replace", index=False)
        df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    con.commit(); con.close()
    print(f"清洗日志 {len(lg)} 条：{lg.rule.value_counts().to_dict() if len(lg) else {}}")
    print("写入", DB, "与", OUT)


if __name__ == "__main__":
    main()
