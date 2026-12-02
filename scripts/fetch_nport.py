"""抓并解析被动基金的 N-PORT 季度持仓（SEC EDGAR）。
用法：python -I scripts/fetch_nport.py            # 按 data/raw/nport/funds.csv 清单抓全部
     python -I scripts/fetch_nport.py QQQ        # 只抓某只
funds.csv 列：ticker,fund_name,cik,series_id,tier   （tier: 头部/中型/小型，按净资产）
每只基金的申报清单来自 EDGAR submissions JSON（按 CIK），多系列信托按 seriesId 过滤。
输出：data/raw/nport/<ticker>/<period>.xml
      data/processed/nport_holdings.csv   基金 × 季度 × 持仓（股数、市值、权重）
      data/processed/nport_funds.csv      基金 × 季度 的净资产、持仓数
"""
import os, sys, csv, json, re
import xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, PROC, sec_get, sec_download

NP = os.path.join(RAW, "nport")
NS = {"n": "http://www.sec.gov/edgar/nport"}

def load_funds():
    with open(os.path.join(NP, "funds.csv"), encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("cik")]

def submissions(cik):
    cik = str(int(cik)).zfill(10)
    d = json.loads(sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json"))
    recent = d["filings"]["recent"]
    rows = [dict(zip(recent.keys(), vals)) for vals in zip(*recent.values())]
    for extra in d["filings"].get("files", []):
        dd = json.loads(sec_get("https://data.sec.gov/submissions/" + extra["name"]))
        rows += [dict(zip(dd.keys(), vals)) for vals in zip(*dd.values())]
    return [r for r in rows if r["form"] in ("NPORT-P", "NPORT-P/A")]

def series_filings(series_id):
    """多系列信托：按 EDGAR 系列号取该系列的 NPORT-P 清单（atom 源），返回 [{accessionNumber, filingDate, reportDate, primaryDocument}]"""
    out, start = [], 0
    while True:
        url = (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={series_id}&type=NPORT-P"
               f"&dateb=&owner=include&start={start}&count=100&output=atom")
        xml = sec_get(url).decode("utf-8", "ignore")
        entries = re.findall(r"<entry>(.*?)</entry>", xml, flags=re.S)
        if not entries:
            break
        for e in entries:
            acc = re.search(r"<accession-nu?mber>([^<]+)<", e)
            fd = re.search(r"<filing-date>([^<]+)<", e)
            typ = re.search(r"<filing-type>([^<]+)<", e)
            if not acc or not typ or not typ.group(1).startswith("NPORT-P"):
                continue
            out.append({"accessionNumber": acc.group(1), "filingDate": fd.group(1) if fd else "",
                        "reportDate": "", "primaryDocument": "primary_doc.xml", "form": typ.group(1)})
        if len(entries) < 100:
            break
        start += 100
    return out

def doc_url(cik, acc, primary):
    acc_nodash = acc.replace("-", "")
    # 展示用的 xsl 路径去掉，取原始 xml
    primary = re.sub(r"^xsl[^/]+/", "", primary)
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{primary}"

def parse(path):
    root = ET.parse(path).getroot()
    g = root.find(".//n:genInfo", NS)
    fi = root.find(".//n:fundInfo", NS)
    series_id = (g.findtext("n:seriesId", default="", namespaces=NS) or "").strip()
    info = {
        "series_name": g.findtext("n:seriesName", default="", namespaces=NS),
        "series_id": series_id,
        "period": g.findtext("n:repPdDate", default="", namespaces=NS),
        "total_assets": fi.findtext("n:totAssets", default="", namespaces=NS) if fi is not None else "",
        "net_assets": fi.findtext("n:netAssets", default="", namespaces=NS) if fi is not None else "",
    }
    rows = []
    for s in root.findall(".//n:invstOrSec", NS):
        t = lambda k: (s.findtext("n:" + k, default="", namespaces=NS) or "").strip()
        isin = s.find("n:identifiers/n:isin", NS)
        tick = s.find("n:identifiers/n:ticker", NS)
        rows.append({
            "name": t("name"), "cusip": t("cusip"),
            "isin": isin.get("value") if isin is not None else "",
            "ticker_in_filing": tick.get("value") if tick is not None else "",
            "shares": t("balance"), "units": t("units"), "value_usd": t("valUSD"),
            "pct_val": t("pctVal"), "asset_cat": t("assetCat"), "issuer_cat": t("issuerCat"),
            "country": t("invCountry"), "payoff": t("payoffProfile"),
        })
    return info, rows

def fetch_fund(fund):
    tk, cik, sid = fund["ticker"], fund["cik"], (fund.get("series_id") or "").strip()
    out = os.path.join(NP, tk)
    os.makedirs(out, exist_ok=True)
    subs = series_filings(sid) if sid else submissions(cik)
    got = 0
    # 同一报告期可能有原件和修正件；按申报日排序，后者覆盖前者
    subs.sort(key=lambda r: r["filingDate"])
    done_path = os.path.join(out, "_done.txt")
    done = set(open(done_path, encoding="utf-8").read().split()) if os.path.exists(done_path) else set()
    for r in subs:
        period = r["reportDate"]
        if period and period < "2019-06-30":
            continue
        if r["accessionNumber"] in done:
            continue
        tmp = os.path.join(out, f"_{r['accessionNumber']}.xml")
        url = doc_url(cik, r["accessionNumber"], r["primaryDocument"])
        if not os.path.exists(tmp):
            try:
                sec_download(url, tmp)
            except Exception as e:
                print(f"  {tk} {r['accessionNumber']} 下载失败 {e}", file=sys.stderr)
                continue
        # 多系列信托：核对 seriesId
        try:
            root = ET.parse(tmp).getroot()
        except ET.ParseError:
            os.remove(tmp)
            continue
        this_sid = (root.findtext(".//n:genInfo/n:seriesId", default="", namespaces=NS) or "").strip()
        period = (root.findtext(".//n:genInfo/n:repPdDate", default="", namespaces=NS) or "").strip()
        if (sid and this_sid != sid) or not period or period < "2019-06-30":
            os.remove(tmp)
            with open(done_path, "a", encoding="utf-8") as f: f.write(r["accessionNumber"] + "\n")
            continue
        os.replace(tmp, os.path.join(out, f"{period}.xml"))
        with open(done_path, "a", encoding="utf-8") as f: f.write(r["accessionNumber"] + "\n")
        got += 1
    print(f"{tk}: {got} 份季报", flush=True)

def build_tables(funds):
    hold_rows, fund_rows = [], []
    for fund in funds:
        tk = fund["ticker"]
        d = os.path.join(NP, tk)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".xml") or fn.startswith("_"):
                continue
            info, rows = parse(os.path.join(d, fn))
            fund_rows.append(dict(ticker=tk, fund_name=fund["fund_name"], tier=fund.get("tier", ""),
                                  n_holdings=len(rows), **info))
            for r in rows:
                hold_rows.append(dict(ticker=tk, period=info["period"], **r))
    def dump(name, rows):
        if not rows:
            return
        with open(os.path.join(PROC, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    dump("nport_holdings.csv", hold_rows)
    dump("nport_funds.csv", fund_rows)
    print(f"持仓行 {len(hold_rows)}，基金季度 {len(fund_rows)}")

if __name__ == "__main__":
    funds = load_funds()
    only = sys.argv[1:] 
    for fund in funds:
        if only and fund["ticker"] not in only:
            continue
        fetch_fund(fund)
    build_tables(funds)
