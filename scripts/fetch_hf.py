"""抓高频数据（周度/日度）到 data/raw/hf/：
  cftc/      CFTC 金融期货持仓报告 TFF（Traders in Financial Futures，仅期货），按年 zip；每次重抓当年与上一年
  proshares/ ProShares 纳指杠杆/反向 ETF 的日度 NAV、份额、规模（官方 csv，已按拆股调整）
  ici/       ICI 周度基金流量：combined_flows_data_YYYY.xls（共同基金+ETF 合计）、flows_data_YYYY.xls（仅共同基金）
             ICI 网站拒绝普通脚本请求，用 curl_cffi 模拟浏览器 TLS；失败则保留已有文件
用法：python -I scripts/fetch_hf.py
"""
import os, sys, time, datetime as dt, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from common import RAW

HF = os.path.join(RAW, "hf")
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
PROSHARES = ["TQQQ", "QLD", "SQQQ", "QID", "PSQ"]
CFTC_FROM = 2010


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def fetch_cftc():
    year = dt.date.today().year
    for y in range(CFTC_FROM, year + 1):
        p = os.path.join(HF, "cftc", f"fut_fin_txt_{y}.zip")
        if os.path.exists(p) and y < year - 1:
            continue  # 历史年份不变
        try:
            data = get(f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{y}.zip")
            if data[:2] == b"PK":
                save(p, data); print(f"CFTC {y}: {len(data):,} bytes")
            else:
                print(f"CFTC {y}: 非 zip 响应，跳过")
        except Exception as e:
            print(f"CFTC {y}: 失败 {e}" + ("（保留旧文件）" if os.path.exists(p) else ""))
        time.sleep(0.5)


def fetch_proshares():
    for t in PROSHARES:
        p = os.path.join(HF, "proshares", f"{t}.csv")
        try:
            data = get(f"https://accounts.profunds.com/etfdata/ByFund/{t}-historical_nav.csv")
            if data.startswith(b"Date,"):
                save(p, data); print(f"ProShares {t}: {data.count(b'\n'):,} 行")
            else:
                print(f"ProShares {t}: 响应不是 csv，跳过")
        except Exception as e:
            print(f"ProShares {t}: 失败 {e}" + ("（保留旧文件）" if os.path.exists(p) else ""))
        time.sleep(0.5)


def fetch_ici():
    try:
        from curl_cffi import requests as cr
    except ImportError:
        print("ICI: 未安装 curl_cffi，跳过（pip install curl_cffi）"); return
    year = dt.date.today().year
    names = [f"combined_flows_data_{year}.xls", f"flows_data_{year}.xls"]
    # 上一年的文件含更早的月度数据（ICI 只保留当年和上一年两份文件）；本地没有或在 1 月时再抓
    for n in (f"combined_flows_data_{year-1}.xls", f"flows_data_{year-1}.xls"):
        if dt.date.today().month == 1 or not os.path.exists(os.path.join(HF, "ici", n)):
            names.append(n)
    for n in names:
        p = os.path.join(HF, "ici", n)
        try:
            r = cr.get("https://www.ici.org/" + n, impersonate="chrome", timeout=60)
            ok = r.status_code == 200 and r.content[:4] == b"\xd0\xcf\x11\xe0"  # OLE2 .xls
            if ok:
                save(p, r.content); print(f"ICI {n}: {len(r.content):,} bytes")
            else:
                print(f"ICI {n}: HTTP {r.status_code}，非 xls" + ("（保留旧文件）" if os.path.exists(p) else ""))
        except Exception as e:
            print(f"ICI {n}: 失败 {e}" + ("（保留旧文件）" if os.path.exists(p) else ""))
        time.sleep(1)


def fetch_ndx_long():
    """纳指100 自 1985 年起的日收盘（问题解答第 5 题：Q4 回撤后的次年年初表现）"""
    try:
        import yfinance as yf, pandas as pd
        d = yf.download("^NDX", start="1985-01-01", progress=False, auto_adjust=False)
        if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
        if len(d) > 5000:
            d[["Close"]].rename(columns={"Close": "ndx_close"}).to_csv(os.path.join(HF, "ndx_long.csv"))
            print(f"纳指长历史：{len(d)} 日")
    except Exception as e:
        print(f"纳指长历史：失败 {e}")


if __name__ == "__main__":
    fetch_cftc(); fetch_proshares(); fetch_ici(); fetch_ndx_long()
