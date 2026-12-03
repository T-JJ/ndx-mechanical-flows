"""“机械性资金”网站的原始数据抓取（全部免费公开来源）。
1. 养老金：美联储 Z.1 资金流量表（经 FRED），季度
2. 行情：^NDX 日K（开高低收）、^GSPC、AGG（债券，含分红复权）
3. 回购：SEC XBRL companyfacts（PaymentsForRepurchaseOfCommonStock、NetIncomeLoss），SEC submissions（8-K 2.02 = 财报发布日）
4. 期权：QQQ 期权链快照（yfinance），每天追加一行汇总到 qqq_options_history.csv
5. 美银基金经理调查：人工整理的 data/raw/flows/fms_manual.csv（不在此抓取）
用法：python -I scripts/fetch_flows.py [--no-sec]
"""
import os, sys, json, time, math, datetime as dt, io, csv
import urllib.request
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, PROC, UA, sec_get

OUT = os.path.join(RAW, "flows")
SEC_DIR = os.path.join(OUT, "sec")
os.makedirs(SEC_DIR, exist_ok=True)
TODAY = dt.date.today()

FRED = {  # 单位：百万美元，季度末市值
    "BOGZ1LM593064105Q": "pension_equity",      # 养老金直接持有的股票
    "BOGZ1LM593064205Q": "pension_fund_shares",  # 养老金持有的共同基金份额（多为股票基金，DC 计划为主）
    "BOGZ1LM594022005Q": "pension_debt",         # 养老金持有的债券
    "BOGZ1FL594090005Q": "pension_total",        # 养老金金融资产合计
    "BOGZ1FL574090005Q": "private_db_dc_total",  # 企业（私人）养老金合计
    "BOGZ1FL224090005Q": "state_local_total",    # 州和地方政府养老金合计
    "BOGZ1FL344090005Q": "federal_total",        # 联邦政府养老金合计
    "BOGZ1LM893064105Q": "us_equity_total",      # 全美股票市值（所有部门）
    # 债券按种类（养老金合计）
    "BOGZ1LM593061105Q": "debt_tsy",             # 美国国债
    "BOGZ1LM593061705Q": "debt_agency",          # 机构债和机构 MBS（房利美、房地美等）
    "BOGZ1LM593063005Q": "debt_corp",            # 公司债和外国债
    # 按类型拆分
    "BOGZ1LM573064105Q": "private_equity",       # 企业（私人）养老金：股票
    "BOGZ1LM574022005Q": "private_debt",         # 企业（私人）养老金：债券
    "BOGZ1LM573061105Q": "private_tsy",
    "BOGZ1LM573061705Q": "private_agency",
    "BOGZ1LM573063005Q": "private_corp",
    "BOGZ1LM223064145Q": "sl_equity",            # 州和地方政府养老金：股票
    "BOGZ1LM223061143Q": "sl_tsy",               # 州和地方政府养老金：国债
    "BOGZ1LM343064105Q": "fed_equity",           # 联邦政府养老金：股票
}

def fred():
    frames = []
    for sid, name in FRED.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        for i in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                raw = urllib.request.urlopen(req, timeout=60).read().decode()
                df = pd.read_csv(io.StringIO(raw))
                break
            except Exception as e:  # noqa
                print("  FRED 重试", sid, e); time.sleep(3 * (i + 1))
        else:
            raise RuntimeError(f"FRED 下载失败 {sid}")
        df.columns = ["q_start", name]
        df[name] = pd.to_numeric(df[name], errors="coerce")
        frames.append(df.set_index("q_start"))
    z = pd.concat(frames, axis=1).reset_index()
    # FRED 用季度第一天标日期，换成季度末
    z["q_end"] = (pd.to_datetime(z["q_start"]) + pd.offsets.QuarterEnd(0)).dt.strftime("%Y-%m-%d")
    z = z[z["q_end"] >= "1990-01-01"].drop(columns="q_start")
    z.to_csv(os.path.join(OUT, "z1_pension.csv"), index=False)
    print("Z.1 养老金", len(z), "个季度，最新", z["q_end"].iloc[-1])

def market():
    import yfinance as yf
    out = {}
    for t in ["^NDX", "^GSPC", "AGG", "QQQ"]:
        h = yf.Ticker(t).history(start="1985-01-01", auto_adjust=(t in ("AGG", "QQQ")))
        h.index = h.index.tz_localize(None).strftime("%Y-%m-%d")
        out[t] = h
    ndx = out["^NDX"][["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    df = ndx.join(out["^GSPC"]["Close"].rename("spx"), how="left") \
            .join(out["AGG"]["Close"].rename("agg_tr"), how="left") \
            .join(out["QQQ"]["Close"].rename("qqq_tr"), how="left")
    df.index.name = "date"
    df = df[df["close"].notna()]
    df.to_csv(os.path.join(OUT, "market_flows.csv"))
    print("行情", len(df), "天，最新", df.index[-1])

def ndx_members():
    """当前纳指成分股：优先用本地 13F 数据库；云端每日任务没有数据库时，用上次保存的名单。"""
    import sqlite3
    db = os.path.join(PROC, "rotation.sqlite")
    saved = os.path.join(OUT, "ndx_members.csv")
    if os.path.exists(db):
        c = sqlite3.connect(db)
        try:
            p = c.execute("select max(period) from universe").fetchone()[0]
            rows = c.execute("select ticker, qqq_weight from universe where period=?", (p,)).fetchall()
            if rows:
                return [(t.rstrip("*"), w) for t, w in rows if t]
        except sqlite3.Error:
            pass
    if os.path.exists(saved):
        d = pd.read_csv(saved)
        return list(zip(d.ticker, d.weight))
    raise RuntimeError("找不到纳指成分股名单")

def sec_buybacks():
    members = ndx_members()
    pd.DataFrame(members, columns=["ticker", "weight"]).to_csv(os.path.join(OUT, "ndx_members.csv"), index=False)
    tick = json.loads(sec_get("https://www.sec.gov/files/company_tickers.json"))
    cikmap = {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in tick.values()}
    facts_rows, er_rows = [], []
    seen = set()
    for t, w in members:
        cik = cikmap.get(t.replace(".", "-"))
        if not cik or cik in seen:
            if not cik: print("  无 CIK", t)
            continue
        seen.add(cik)
        fp = os.path.join(SEC_DIR, f"facts_{cik}.json")
        if not os.path.exists(fp) or time.time() - os.path.getmtime(fp) > 6 * 86400:
            try:
                open(fp, "wb").write(sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"))
            except Exception as e:  # noqa
                print("  companyfacts 失败", t, e); continue
        f = json.load(open(fp, encoding="utf-8"))
        g = f.get("facts", {}).get("us-gaap", {})
        for concept in ["PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity", "NetIncomeLoss"]:
            for unit, arr in g.get(concept, {}).get("units", {}).items():
                if unit != "USD": continue
                for x in arr:
                    if x.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A") or "start" not in x: continue
                    facts_rows.append([t, cik, concept, x["start"], x["end"], x["val"], x.get("fy"), x.get("fp"), x.get("form"), x.get("filed")])
        sp = os.path.join(SEC_DIR, f"sub_{cik}.json")
        if not os.path.exists(sp) or time.time() - os.path.getmtime(sp) > 6 * 86400:
            try:
                open(sp, "wb").write(sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json"))
            except Exception as e:  # noqa
                print("  submissions 失败", t, e); continue
        s = json.load(open(sp, encoding="utf-8"))["filings"]["recent"]
        for form, fd, rd, items in zip(s["form"], s["filingDate"], s["reportDate"], s.get("items", [""] * len(s["form"]))):
            if form == "8-K" and "2.02" in (items or ""):
                er_rows.append([t, cik, "earnings", fd, rd])
            elif form in ("10-Q", "10-K"):
                er_rows.append([t, cik, form, fd, rd])
    pd.DataFrame(facts_rows, columns=["ticker", "cik", "concept", "start", "end", "val", "fy", "fp", "form", "filed"]) \
        .to_csv(os.path.join(OUT, "buyback_facts.csv"), index=False)
    pd.DataFrame(er_rows, columns=["ticker", "cik", "kind", "filed", "report_date"]) \
        .to_csv(os.path.join(OUT, "earnings_dates.csv"), index=False)
    print("回购事实", len(facts_rows), "行；财报/季报日期", len(er_rows), "行；公司", len(seen))

def _npdf(x): return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

def options_snapshot():
    """QQQ 全部到期日的期权链 → 按行权价算做市商 Gamma 敞口（行业惯例：认购为正、认沽为负）。"""
    import yfinance as yf
    tk = yf.Ticker("QQQ")
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    asof = tk.history(period="5d").index[-1].strftime("%Y-%m-%d")
    rows = []
    for exp in tk.options:
        T = (pd.Timestamp(exp) - pd.Timestamp(asof)).days / 365.0
        if T < 0 or T > 1.0:  # 一年内到期的才有明显 Gamma
            continue
        T = max(T, 1 / 365)
        ch = tk.option_chain(exp)
        for kind, df in (("call", ch.calls), ("put", ch.puts)):
            for _, r in df.iterrows():
                K, iv, oi, vol = r["strike"], r.get("impliedVolatility"), r.get("openInterest"), r.get("volume")
                oi = 0 if pd.isna(oi) else float(oi); vol = 0 if pd.isna(vol) else float(vol)
                rows.append([exp, kind, K, iv, oi, vol, T])
        time.sleep(0.3)
    ch = pd.DataFrame(rows, columns=["exp", "kind", "strike", "iv", "oi", "volume", "T"])
    # Yahoo 在美股收盘后到次日开盘前，有时会把持仓量清零、隐含波动率乱填；这种快照不用，保留上一份
    if ch["oi"].sum() < 1_000_000:
        print(f"QQQ 期权：持仓量异常（合计 {ch['oi'].sum():,.0f} 张），沿用上一份快照"); return
    ch = ch[(ch["iv"] > 0.01) & (ch["iv"] < 3)]

    def gex_at(S):
        d1 = (ch["strike"].rdiv(S).apply(math.log) + 0.5 * ch["iv"] ** 2 * ch["T"]) / (ch["iv"] * ch["T"].pow(0.5))
        gamma = d1.apply(_npdf) / (S * ch["iv"] * ch["T"].pow(0.5))
        sign = ch["kind"].map({"call": 1, "put": -1})
        # 每变动 1% 时做市商需要买卖的美元：gamma × OI × 100 × S² × 1%
        return sign * gamma * ch["oi"] * 100 * S * S * 0.01

    ch["gex"] = gex_at(spot)
    prof = ch.groupby("strike")["gex"].sum()
    lo, hi = spot * 0.85, spot * 1.15
    grid = [lo + (hi - lo) * i / 60 for i in range(61)]
    curve = [(S, float(gex_at(S).sum())) for S in grid]
    flip = None
    for (s1, g1), (s2, g2) in zip(curve, curve[1:]):
        if g1 < 0 <= g2 or g1 > 0 >= g2:
            flip = s1 + (s2 - s1) * (-g1) / (g2 - g1) if g2 != g1 else s1
            if abs(flip - spot) < spot * 0.15: break
    calls, puts = ch[ch.kind == "call"], ch[ch.kind == "put"]
    summ = dict(date=asof, spot=spot, total_gex=float(ch["gex"].sum()), zero_gamma=flip,
                call_oi=float(calls.oi.sum()), put_oi=float(puts.oi.sum()),
                call_vol=float(calls.volume.sum()), put_vol=float(puts.volume.sum()),
                pc_oi=float(puts.oi.sum() / max(calls.oi.sum(), 1)), pc_vol=float(puts.volume.sum() / max(calls.volume.sum(), 1)),
                call_wall=float(prof.idxmax()), put_wall=float(prof.idxmin()))
    hist_p = os.path.join(OUT, "qqq_options_history.csv")
    hist = pd.read_csv(hist_p) if os.path.exists(hist_p) else pd.DataFrame()
    hist = pd.concat([hist[hist.get("date", pd.Series(dtype=str)) != asof] if len(hist) else hist, pd.DataFrame([summ])])
    hist.sort_values("date").to_csv(hist_p, index=False)
    p = prof[(prof.index > spot * 0.8) & (prof.index < spot * 1.2)].reset_index()
    p.columns = ["strike", "gex"]
    p.to_csv(os.path.join(OUT, "qqq_gex_latest.csv"), index=False)
    pd.DataFrame(curve, columns=["spot", "gex"]).to_csv(os.path.join(OUT, "qqq_gex_curve.csv"), index=False)
    print("QQQ 期权", asof, "现价", round(spot, 2), "总 Gamma（每 1%，亿美元）", round(summ["total_gex"] / 1e8, 1), "翻转点", flip and round(flip, 1))

LEV = {"TQQQ": 3, "QLD": 2, "SQQQ": -3, "QID": -2, "PSQ": -1}


def lev_latest():
    """ProShares 纳指杠杆/反向 ETF 最新规模（每天），用来算“纳指每涨跌 1% 要调多少”。"""
    rows = []
    for t, L in LEV.items():
        req = urllib.request.Request(f"https://accounts.profunds.com/etfdata/ByFund/{t}-historical_nav.csv", headers={"User-Agent": UA})
        d = pd.read_csv(io.BytesIO(urllib.request.urlopen(req, timeout=60).read()), nrows=5)
        x = d.iloc[0]
        rows.append(dict(ticker=t, leverage=L, date=pd.to_datetime(x["Date"]).strftime("%Y-%m-%d"), aum=float(x["Assets Under Management"])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lev_etf_latest.csv"), index=False)
    print("杠杆 ETF 最新规模", rows[0]["date"], f"合计 {sum(r['aum'] for r in rows)/1e8:,.0f} 亿美元")


US_PENSION = r"RETIRE|PENSION|EMPLOYEES|STRS|PERS|INVESTMENT BOARD|BOARD OF ADMINISTRATION|TEACHER"
NON_US = r"INSURANCE|ANNUITY|ONTARIO|CANADA|PROVIDA|SIEMENS|PDN|PUBLIC SECTOR PENSION|ALECTA|MENORA|BRITISH|AP-FONDEN|TJANSTEPENSION|AMF |TESCO|KERREN|KEREN|NATIONAL PENSION SERVICE|ATUDOT|CLAL|OPSEU|SABIC|RAILWAY PENSION|MIGDAL|LOCAL PENSIONS PARTNERSHIP|PFA |MEITAV|COLLEGES OF APPLIED|ADVISORS"


def pension_weights():
    """美国养老金在纳指成分股里的持仓比例（13F 最新一期）+ 每只股票近 20 天日均成交额。
    需要本地 13F 数据库；云端每日任务没有数据库时沿用上次的文件。"""
    import sqlite3, re
    db = os.path.join(PROC, "rotation.sqlite")
    vol_p, px_p = os.path.join(RAW, "market", "stock_volume_daily.csv"), os.path.join(RAW, "market", "stock_close_daily.csv")
    if not (os.path.exists(db) and os.path.exists(vol_p) and os.path.exists(px_p)):
        print("养老金持仓权重：没有本地 13F 数据库，沿用上次结果"); return
    c = sqlite3.connect(db)
    m = pd.read_sql("select cik, name from managers where type='institution'", c)
    nm = m.name.str.upper()
    pm = m[nm.str.contains(US_PENSION) & ~nm.str.contains(NON_US)]
    p = c.execute("select max(period) from holdings").fetchone()[0]
    h = pd.read_sql("select cik, cusip8, value_usd from holdings where period=?", c, params=(p,))
    h = h[h.cik.isin(pm.cik)]
    cm = pd.read_sql("select cusip8, ticker, name from cusip_master", c).drop_duplicates("cusip8")
    g = h.groupby("cusip8").value_usd.sum().reset_index().merge(cm, how="left")
    g = g.dropna(subset=["ticker"]).groupby("ticker").agg(name=("name", "first"), value=("value_usd", "sum")).reset_index()
    g["weight"] = g.value / g.value.sum()
    vol = pd.read_csv(vol_p, index_col="date").tail(20); px = pd.read_csv(px_p, index_col="date").tail(20)
    adv = (vol * px.reindex(vol.index)).mean()
    g["adv"] = g.ticker.str.rstrip("*").map(adv)
    g["period"] = p; g["n_filers"] = h.cik.nunique()
    g.sort_values("weight", ascending=False).to_csv(os.path.join(OUT, "pension_ndx_weights.csv"), index=False)
    print("养老金纳指持仓权重", p, "机构", h.cik.nunique(), "股票", len(g))


def market_size():
    """美股总市值（威尔希尔 5000 指数点位 ≈ 十亿美元）和纳指 100 成分股总市值，每天一行。"""
    import yfinance as yf
    w = yf.Ticker("^W5000").history(period="10d").Close.dropna()
    mem = pd.read_csv(os.path.join(OUT, "ndx_members.csv")).ticker.tolist()
    cap = 0.0; n = 0
    for t in mem:
        try:
            v = yf.Ticker(t.replace(".", "-")).fast_info["marketCap"]
            if v: cap += float(v); n += 1
        except Exception:
            pass
    row = pd.DataFrame([dict(date=str(w.index[-1].date()), w5000=float(w.iloc[-1]), ndx_cap=cap / 1e9, n=n)])
    fp = os.path.join(OUT, "market_size.csv")
    if os.path.exists(fp):
        old = pd.read_csv(fp); row = pd.concat([old[old.date != row.date.iloc[0]], row])
    row.to_csv(fp, index=False)
    print("市值", row.iloc[-1].to_dict())

if __name__ == "__main__":
    steps = [("Z.1", fred), ("行情", market), ("期权", options_snapshot), ("杠杆ETF", lev_latest), ("养老金持仓权重", pension_weights), ("市值", market_size)]
    if "--no-sec" not in sys.argv:
        steps.append(("SEC 回购", sec_buybacks))
    bad = []
    for name, fn in steps:
        try:
            fn()
        except Exception as e:  # noqa
            import traceback; traceback.print_exc()
            bad.append(name)
    if bad:
        print("失败：", bad); sys.exit(1)
