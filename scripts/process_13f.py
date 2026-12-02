"""流式处理 13F 季度数据包：只保留纳指100历史成分（全部季度的并集）和主要 ETF 的持仓行。
用法：python -I scripts/process_13f.py            # 处理 data/raw/13f 下所有尚未处理的 zip
输出：data/processed/13f/<包名>_filings.csv       每份申报：CIK、机构名、报告期、申报日、类型、修正类型、申报总市值、持仓条数
      data/processed/13f/<包名>_holdings.csv.gz   过滤后的持仓行
"""
import os, sys, csv, zipfile, io, glob
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, PROC

OUT = os.path.join(PROC, "13f")
KEEP = ["ACCESSION_NUMBER", "NAMEOFISSUER", "TITLEOFCLASS", "CUSIP", "VALUE", "SSHPRNAMT",
        "SSHPRNAMTTYPE", "PUTCALL", "INVESTMENTDISCRETION", "OTHERMANAGER"]

def cusip_sets():
    u = pd.read_csv(os.path.join(PROC, "universe.csv"), dtype=str)
    e = pd.read_csv(os.path.join(PROC, "etf_cusips.csv"), dtype=str)
    return set(u.cusip.str[:8]), set(e.cusip.str[:8])

def member(z, name):
    """包内文件可能带子目录或大小写不同，按文件名匹配。"""
    for i in z.infolist():
        if i.filename.rsplit("/", 1)[-1].upper() == name.upper():
            return i.filename
    raise KeyError(name)

def read_tsv(z, name, **kw):
    with z.open(member(z, name)) as f:
        return pd.read_csv(f, sep="\t", dtype=str, quoting=csv.QUOTE_NONE, encoding="utf-8",
                           encoding_errors="replace", on_bad_lines="warn", **kw)

def process(zpath, stock8, etf8):
    name = os.path.basename(zpath).replace(".zip", "")
    fout = os.path.join(OUT, f"{name}_filings.csv")
    hout = os.path.join(OUT, f"{name}_holdings.csv.gz")
    if os.path.exists(fout) and os.path.exists(hout):
        return
    z = zipfile.ZipFile(zpath)
    sub = read_tsv(z, "SUBMISSION.tsv")
    cov = read_tsv(z, "COVERPAGE.tsv", usecols=["ACCESSION_NUMBER", "ISAMENDMENT", "AMENDMENTTYPE",
                                                 "FILINGMANAGER_NAME", "REPORTTYPE"])
    summ = read_tsv(z, "SUMMARYPAGE.tsv", usecols=["ACCESSION_NUMBER", "TABLEENTRYTOTAL", "TABLEVALUETOTAL"])
    filings = sub.merge(cov, on="ACCESSION_NUMBER", how="left").merge(summ, on="ACCESSION_NUMBER", how="left")
    filings["FILING_DATE"] = pd.to_datetime(filings["FILING_DATE"], format="%d-%b-%Y").dt.strftime("%Y-%m-%d")
    filings["PERIODOFREPORT"] = pd.to_datetime(filings["PERIODOFREPORT"], format="%d-%b-%Y").dt.strftime("%Y-%m-%d")
    filings["source_zip"] = name
    parts, n_all, sums = [], 0, []
    with z.open(member(z, "INFOTABLE.tsv")) as f:
        for chunk in pd.read_csv(f, sep="\t", dtype=str, usecols=KEEP, quoting=csv.QUOTE_NONE,
                                 encoding="utf-8", encoding_errors="replace", on_bad_lines="warn", chunksize=1_000_000):
            n_all += len(chunk)
            # 每份申报全表市值合计与行数（封面 TABLEVALUETOTAL 单位不可靠，用这个替代）
            v = pd.to_numeric(chunk["VALUE"], errors="coerce")
            sums.append(pd.DataFrame({"acc": chunk["ACCESSION_NUMBER"], "v": v}).groupby("acc")["v"].agg(["sum", "size"]))
            c8 = chunk["CUSIP"].fillna("").str.strip().str.upper().str[:8]
            m_stock, m_etf = c8.isin(stock8), c8.isin(etf8)
            sel = chunk[m_stock | m_etf].copy()
            sel["is_etf"] = m_etf[m_stock | m_etf].astype(int).values
            sel["CUSIP"] = c8[m_stock | m_etf].values  # 统一存 8 位（第 9 位是校验位，部分机构填错）
            parts.append(sel)
            print(f"    {n_all:>10,} 行 … 保留 {sum(len(p) for p in parts):,}", end="\r", flush=True)
    hold = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=KEEP + ["is_etf"])
    # 每份申报在全表里的行数（用于判断是否完整），以及过滤后的行数
    agg = pd.concat(sums).groupby(level=0).sum() if sums else pd.DataFrame(columns=["sum", "size"])
    filings["value_sum_all"] = filings["ACCESSION_NUMBER"].map(agg["sum"])
    filings["n_rows_total"] = filings["ACCESSION_NUMBER"].map(agg["size"]).fillna(0).astype(int)
    cnt = hold.groupby("ACCESSION_NUMBER").size()
    filings["n_rows_kept"] = filings["ACCESSION_NUMBER"].map(cnt).fillna(0).astype(int)
    hold.to_csv(hout, index=False, compression="gzip")
    filings.to_csv(fout, index=False, encoding="utf-8-sig")
    print(f"\n  {name}: 申报 {len(filings):,}，INFOTABLE {n_all:,} 行，保留 {len(hold):,} 行")

def main():
    stock8, etf8 = cusip_sets()
    print(f"成分 CUSIP(8位) {len(stock8)}，ETF {len(etf8)}")
    zips = sorted(glob.glob(os.path.join(RAW, "13f", "*.zip")))
    for zp in zips:
        print(f"==> {os.path.basename(zp)}", flush=True)
        process(zp, stock8, etf8)

if __name__ == "__main__":
    main()
