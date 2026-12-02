"""用 QQQ 的 N-PORT 季度持仓定义“每季度末的纳指100成分、权重、季末价格”，并把 CUSIP 映射成股票代码。
输出：data/processed/universe.csv      period × cusip：名称、QQQ 持股、市值、权重、隐含季末价
      data/processed/cusip_master.csv  cusip → ticker、名称、首末出现季度（OpenFIGI + Invesco 官方持仓接口）
      data/processed/etf_cusips.csv    用于“配置型/财富管理”去噪的主要 ETF CUSIP
"""
import os, sys, json, time, csv, glob, urllib.request
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, PROC

ETFS = {  # 用来识别“主要买 ETF 的配置型机构”，不计入个股统计
    "78462F103": "SPY", "464287200": "IVV", "922908363": "VOO", "922908769": "VTI", "46090E103": "QQQ",
    "464287655": "IWM", "922908736": "VUG", "921943858": "VEA", "922042858": "VWO", "464287226": "AGG",
    "921937835": "BND", "464287465": "EFA", "46432F842": "IEFA", "921908844": "VIG", "81369Y803": "XLK",
    "92204A702": "VGT", "808524797": "SCHD", "78467X109": "DIA", "78463V107": "GLD", "464287432": "TLT",
    "922908553": "VTV", "922908629": "VXUS", "46138G649": "QQQM", "78464A698": "XLF", "464287622": "IWF",
    "464287614": "IWD", "464287598": "IJH", "464287804": "IJR", "922908744": "VV", "92206C409": "VB",
}

MANUAL = {  # OpenFIGI 免 key 查不到或已退市/换 CUSIP 的，手工对照
    "438516106": "HON", "512807108": "LRCX", "86800U104": "SMCI", "884903808": "TRI", "G06242104": "TEAM",
    "G39387108": "GFS", "G5480U104": "LBTYA", "G5480U120": "LBTYK", "G5876H105": "MRVL", "G96629103": "WTW",
    "M22465104": "CHKP", "N59465109": "MYL",
    # 退市/并购后 OpenFIGI 只剩境外挂牌代码的，按当时美股代码记
    "00507V109": "ATVI", "156782104": "CERN", "177376100": "CTXS", "285512109": "EA", "22943F100": "TCOM",
    "549498103": "LCID", "81181C104": "SGEN", "812578102": "SGEN", "82968B103": "SIRI", "848637104": "SPLK",
    "871503108": "SYMC", "03662Q105": "ANSS", "046353108": "AZN",
}

def openfigi(cusips, cache):
    """OpenFIGI 免 key 限速：每分钟 25 次请求，每次最多 10 个 job。"""
    todo = [c for c in cusips if c not in cache]
    for i in range(0, len(todo), 10):
        batch = todo[i:i + 10]
        body = json.dumps([{"idType": "ID_CUSIP", "idValue": c} for c in batch]).encode()
        req = urllib.request.Request("https://api.openfigi.com/v3/mapping", data=body,
                                     headers={"Content-Type": "application/json", "User-Agent": "ndx-rotation-tracker"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    res = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    time.sleep(20); continue
                raise
        else:
            res = [{} for _ in batch]
        for c, item in zip(batch, res):
            data = item.get("data") or []
            # 优先美股综合代码（exchCode US），其次任意
            pick = next((d for d in data if d.get("exchCode") == "US"), data[0] if data else None)
            cache[c] = {"ticker": pick.get("ticker", "") if pick else "",
                        "figi_name": pick.get("name", "") if pick else "",
                        "security_type": pick.get("securityType", "") if pick else "",
                        "note": "" if pick else item.get("warning", item.get("error", "not found"))}
        print(f"  OpenFIGI {i + len(batch)}/{len(todo)}", flush=True)
        time.sleep(2.6)
    return cache

def main():
    h = pd.read_csv(os.path.join(PROC, "nport_holdings.csv"), dtype=str)
    h = h[(h.ticker == "QQQ") & (h.asset_cat == "EC")].copy()
    for c in ["shares", "value_usd", "pct_val"]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h["cusip"] = h["cusip"].str.strip().str.upper()
    h = h[h.cusip.str.len() == 9]
    # 同一 CUSIP 同期多行（极少）合并
    g = h.groupby(["period", "cusip"], as_index=False).agg(name=("name", "first"), isin=("isin", "first"),
                                                            qqq_shares=("shares", "sum"), qqq_value=("value_usd", "sum"))
    tot = g.groupby("period")["qqq_value"].transform("sum")
    g["qqq_weight"] = g["qqq_value"] / tot
    g["price_qend"] = g["qqq_value"] / g["qqq_shares"]
    g = g.sort_values(["period", "qqq_weight"], ascending=[True, False])
    g["rank"] = g.groupby("period").cumcount() + 1

    # CUSIP -> ticker
    cache_path = os.path.join(PROC, "cusip_master.csv")
    cache = {}
    if os.path.exists(cache_path):
        for r in csv.DictReader(open(cache_path, encoding="utf-8-sig")):
            if r.get("ticker"):
                cache[r["cusip"]] = {k: r.get(k, "") for k in ["ticker", "figi_name", "security_type", "note"]}
    # Invesco 官方持仓接口（含 cusip+ticker）
    for fn in glob.glob(os.path.join(os.path.dirname(RAW), "..", "..", "网安板块", "data", "raw", "qqq_holdings", "qqq_holdings_*.json")) + \
              glob.glob(os.path.join(RAW, "market", "qqq_holdings_*.json")):
        try:
            d = json.load(open(fn, encoding="utf-8"))
            for x in d.get("holdings", []):
                if x.get("cusip") and x.get("ticker") and x["cusip"] not in cache:
                    cache[x["cusip"]] = {"ticker": x["ticker"], "figi_name": x.get("issuerName", ""),
                                         "security_type": x.get("securityTypeCode", ""), "note": "invesco"}
        except Exception as e:
            print("  跳过", fn, e)
    for c, t in MANUAL.items():
        cache[c] = {"ticker": t, "figi_name": "", "security_type": "Common Stock", "note": "manual"}
    for c, m in cache.items():  # 境外挂牌代码带货币后缀的，去掉后缀
        t = m.get("ticker", "")
        for suf in ("EUR", "CHF", "GBP", "USD"):
            if len(t) > 4 and t.endswith(suf):
                m["ticker"] = t[:-3]; m["note"] = (m.get("note") or "") + " strip-" + suf
    allc = sorted(g.cusip.unique())
    missing = [c for c in allc if c not in cache]
    print(f"成分 CUSIP 共 {len(allc)}，待 OpenFIGI 映射 {len(missing)}")
    if missing:
        openfigi(missing, cache)
    first = g.groupby("cusip")["period"].min(); last = g.groupby("cusip")["period"].max()
    names = g.groupby("cusip")["name"].last()
    rows = []
    for c in allc:
        m = cache.get(c, {})
        rows.append({"cusip": c, "ticker": m.get("ticker", ""), "name": names[c], "figi_name": m.get("figi_name", ""),
                     "security_type": m.get("security_type", ""), "first_period": first[c], "last_period": last[c],
                     "note": m.get("note", "")})
    pd.DataFrame(rows).to_csv(cache_path, index=False, encoding="utf-8-sig")
    g["ticker"] = g["cusip"].map({r["cusip"]: r["ticker"] for r in rows})
    g.to_csv(os.path.join(PROC, "universe.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([{"cusip": k, "ticker": v} for k, v in ETFS.items()]).to_csv(os.path.join(PROC, "etf_cusips.csv"), index=False)
    nomap = [r for r in rows if not r["ticker"]]
    print(f"universe 行 {len(g)}，季度 {g.period.nunique()}，未映射代码 {len(nomap)}: {[(r['cusip'], r['name']) for r in nomap]}")

if __name__ == "__main__":
    main()
