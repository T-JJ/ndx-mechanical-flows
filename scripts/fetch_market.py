"""yfinance 抓行情：纳指100(^NDX)、纳指波动率(^VXN)、QQQ 日线；成分股（历史并集）日线不复权收盘 + 拆股记录。
输出：data/raw/market/index_daily.csv        date, ndx_close, vxn_close, qqq_close, qqq_volume
      data/raw/market/stock_close_daily.csv  date × ticker 不复权收盘（用于把 13F 市值换算核对、季末价）
      data/raw/market/splits.csv             ticker, date, ratio
      data/processed/quarter_prices.csv      period × ticker 季末收盘 + 该季拆股累计比
"""
import os, sys, time
import pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, PROC

OUT = os.path.join(RAW, "market")
START = "2019-01-01"

def main():
    m = pd.read_csv(os.path.join(PROC, "cusip_master.csv"), dtype=str)
    tickers = sorted({t.replace(".", "-") for t in m.ticker.dropna() if t})
    # 指数
    idx = yf.download(["^NDX", "^VXN", "QQQ"], start=START, auto_adjust=False, progress=False, threads=True)
    out = pd.DataFrame({"ndx_close": idx["Close"]["^NDX"], "vxn_close": idx["Close"]["^VXN"],
                        "qqq_close": idx["Close"]["QQQ"], "qqq_volume": idx["Volume"]["QQQ"]})
    out.index.name = "date"
    out.dropna(subset=["ndx_close"]).to_csv(os.path.join(OUT, "index_daily.csv"))
    print("指数日线", len(out), out.index.min().date(), "→", out.index.max().date())
    # 成分股日线（不复权）与拆股
    px = yf.download(tickers, start=START, auto_adjust=False, progress=False, threads=True, actions=True)
    close = px["Close"]; close.index.name = "date"
    ok = close.columns[close.notna().any()]
    missing = sorted(set(tickers) - set(ok))
    close[ok].to_csv(os.path.join(OUT, "stock_close_daily.csv"))
    sp = px["Stock Splits"][ok].stack()
    sp = sp[sp > 0].reset_index(); sp.columns = ["date", "ticker", "ratio"]
    sp.to_csv(os.path.join(OUT, "splits.csv"), index=False)
    print(f"成分股 {len(tickers)}，有数据 {len(ok)}，无数据(多为退市) {missing}")
    print(f"拆股记录 {len(sp)}（2021 年后 {int((sp.date >= '2021-01-01').sum())} 次）")
    # 季末价 + 季内拆股比
    qe = close[ok].resample("QE").last()
    qe.index = qe.index.strftime("%Y-%m-%d"); qe.index.name = "period"
    long = qe.stack().reset_index(); long.columns = ["period", "ticker", "close_qend"]
    sp["period"] = pd.to_datetime(sp["date"]).dt.to_period("Q").dt.end_time.dt.strftime("%Y-%m-%d")
    spq = sp.groupby(["period", "ticker"])["ratio"].prod().reset_index().rename(columns={"ratio": "split_in_quarter"})
    long = long.merge(spq, on=["period", "ticker"], how="left")
    long["split_in_quarter"] = long["split_in_quarter"].fillna(1.0)
    long.to_csv(os.path.join(PROC, "quarter_prices.csv"), index=False)
    print("季末价表", len(long))

if __name__ == "__main__":
    main()
