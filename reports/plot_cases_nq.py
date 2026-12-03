"""案例复盘用的 15 分钟K线：纳指 100 期货主连（Yahoo: NQ=F），含夜盘。
指数上的关键点位（200 日均线、支撑带、12 个月趋势价位）按前一交易日收盘的期现比例换算成期货点位。
用法：python -I -X utf8 reports/plot_cases_nq.py
"""
import os
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import yfinance as yf

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]; plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UP, DN, INK, MUTED, GRID, ACC, NIGHT = "#2a78d6", "#e34948", "#0b0b0b", "#898781", "#e1e0d9", "#6250d6", "#f1f0ec"

raw_p = os.path.join(BASE, "data", "raw", "hf", "intraday_NQ_15m.csv")
if not os.path.exists(raw_p) or pd.Timestamp.now() - pd.Timestamp(os.path.getmtime(raw_p), unit="s") > pd.Timedelta(hours=6):
    h = yf.Ticker("NQ=F").history(period="60d", interval="15m")
    h.to_csv(raw_p)
F = pd.read_csv(raw_p, index_col=0)
F.index = pd.to_datetime(F.index, utc=True).tz_convert("America/New_York")
ndx = pd.read_csv(os.path.join(BASE, "data", "raw", "flows", "market_flows.csv"), index_col="date", parse_dates=True)["close"]


def session_day(t):  # 期货交易日：前一天 18:00 起算
    return (t + pd.Timedelta(hours=6)).normalize().tz_localize(None)


F["tday"] = [session_day(t) for t in F.index]
F["rth"] = [(t.hour, t.minute) >= (9, 30) and (t.hour, t.minute) < (16, 0) for t in F.index]


def rth_close(day):
    x = F[(F.tday == day) & F.rth]
    return float(x.Close.iloc[-1])


def ratio(prev_day):  # 期货 / 指数
    return rth_close(prev_day) / float(ndx[prev_day])


def draw(d, title, foot, out, levels, notes, ylim):
    N = len(d); x = np.arange(N)
    fig, (ax, av) = plt.subplots(2, 1, figsize=(13, 7.2), sharex=True, gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.05})
    fig.patch.set_facecolor("#fcfcfb")
    # 夜盘底色
    for i in range(N):
        if not d.rth.iloc[i]:
            ax.axvspan(i - 0.5, i + 0.5, color=NIGHT, lw=0, zorder=0); av.axvspan(i - 0.5, i + 0.5, color=NIGHT, lw=0, zorder=0)
    for i, (o, hh, l, c) in enumerate(d[["Open", "High", "Low", "Close"]].values):
        col = UP if c >= o else DN
        ax.vlines(i, l, hh, color=col, lw=0.8, zorder=2); ax.add_patch(plt.Rectangle((i - 0.32, min(o, c)), 0.64, max(abs(c - o), 2), color=col, zorder=2))
    av.bar(x, d.Volume / 1e3, color=[UP if c >= o else DN for o, c in zip(d.Open, d.Close)], width=0.7, zorder=2)
    for lv in levels:
        kind = lv.get("kind", "line")
        if kind == "band":
            ax.axhspan(lv["lo"], lv["hi"], color=ACC, alpha=.16, zorder=1)
        else:
            ax.axhline(lv["y"], color=lv.get("color", ACC), lw=lv.get("lw", 1.4), ls=lv.get("ls", "--"), zorder=1)
        if lv.get("text"):
            ax.text(lv.get("tx", N - 1), lv.get("ty", lv.get("y", lv.get("hi"))), lv["text"], color=lv.get("color", ACC), fontsize=10,
                    ha=lv.get("ha", "right"), va=lv.get("va", "bottom"), zorder=3)
    kw = dict(fontsize=10, color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1), zorder=4)
    for n in notes:
        ax.annotate(n["t"], xy=n["xy"], xytext=n["xyt"], ha=n.get("ha", "right"), **kw)
    days = list(dict.fromkeys(d.tday))
    starts = [int(np.where(d.tday.values == np.datetime64(dd))[0][0]) for dd in days]
    for s in starts[1:]:
        for a in (ax, av): a.axvline(s - 0.5, color=GRID, lw=1)
    ends = starts[1:] + [N]
    ax.set_xticks([(s + e - 1) / 2 for s, e in zip(starts, ends)]); av.set_xticklabels([pd.Timestamp(dd).strftime("%m/%d") for dd in days])
    for a in (ax, av):
        a.set_facecolor("#fcfcfb"); a.grid(axis="y", color=GRID, lw=.8); a.tick_params(colors=MUTED)
        for sp in a.spines.values(): sp.set_visible(False)
    ax.set_xlim(-1, N); ax.set_ylim(*ylim); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:,.0f}"))
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=10)
    av.set_ylabel("期货成交量\n（千手）", color=MUTED, fontsize=9.5)
    fig.text(0.01, 0.005, foot, fontsize=9, color=MUTED)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)
    print("已生成", out)


def idx_of(d, t):
    return int(np.argmin(np.abs((d.index - t).total_seconds())))


# ---------------- 案例一：11 月 5 日
D1 = pd.Timestamp("2026-11-05"); P1 = pd.Timestamp("2026-11-04")
r1 = ratio(P1)
L = 27970 * r1
d = F[(F.tday >= "2026-11-02") & (F.tday <= "2026-11-06")].copy()
day = d[(d.tday == D1) & d.rth]
o1 = day.iloc[0]; low_am = day[day.index.hour < 11].Low.min(); t_am = day[day.index.hour < 11].Low.idxmin()
lo = day.Low.min(); t_lo = day.Low.idxmin(); cl = day.Close.iloc[-1]; pc = rth_close(P1)
notes = [
    dict(t=f"① 9:30–9:45 第一根K线就跌破\n开 {o1.Open:,.0f}，收 {o1.Close:,.0f}", xy=(idx_of(d, o1.name), o1.Close), xyt=(idx_of(d, o1.name) - 22, L - 1000)),
    dict(t=f"② {t_am:%H:%M} 那根低点 {low_am:,.0f}\n跌破后已再跌 {1 - low_am / L:.1%}", xy=(idx_of(d, t_am), low_am), xyt=(idx_of(d, t_am) - 22, low_am - 350)),
    dict(t=f"③ 全天最低 {lo:,.0f}，收盘 {cl:,.0f}\n比 {L:,.0f} 再跌 {1 - lo / L:.1%}", xy=(idx_of(d, t_lo), lo), xyt=(idx_of(d, t_lo) + 6, lo - 450), ha="left"),
]
levels = [dict(y=L, text=f"止损/趋势位 ≈ {L:,.0f}（指数 200 日均线 27,970 换算到期货）", ty=L + 15),
          dict(y=pc, color=MUTED, lw=1, ls=":", text=f"11/4 收盘 {pc:,.0f}", ty=pc + 15)]
draw(d, f"纳指 100 期货 15 分钟K线：11 月 5 日开盘 15 分钟内跌破 {L:,.0f}，之后再跌 {1 - lo / L:.1%}",
     "蓝=收涨、红=收跌；灰底=夜盘（美东 16:00–次日 9:30）。数据：Yahoo Finance NQ=F（纳指 100 期货主连）15 分钟线。指数点位按 11/4 收盘期现比例换算。",
     os.path.join(BASE, "docs", "img", "crash_20261105_nq.png"), levels, notes, (d.Low.min() - 600, d.High.max() + 250))

# ---------------- 案例二：11 月 20 日
D2 = pd.Timestamp("2026-11-20"); P2 = pd.Timestamp("2026-11-19"); N2 = pd.Timestamp("2026-11-23")
r2 = ratio(P2)
blo, bhi, bmid, trend = 26405 * r2, 26540 * r2, 26482 * r2, 24640 * r2
d = F[(F.tday >= "2026-11-17") & (F.tday <= "2026-11-24")].copy()
day = d[(d.tday == D2) & d.rth]; nxt = d[(d.tday == N2) & d.rth]
o2 = day.iloc[0]; pc2 = rth_close(P2); first_low = o2.Low
brk = day[day.Low < first_low]; t_brk = brk.index[0] if len(brk) else o2.name
lo2 = day.Low.min(); cl2 = day.Close.iloc[-1]
last2 = day[day.index >= day.index[-1] - pd.Timedelta(hours=1, minutes=45)]
drop2 = cl2 / last2.Open.iloc[0] - 1
notes = [
    dict(t=f"① 期货夜盘已跌，正式开盘 {o2.Open:,.0f}\n在支撑带下方，比 11/19 收盘 {pc2:,.0f} 低 {1 - o2.Open / pc2:.1%}", xy=(idx_of(d, o2.name), o2.Open), xyt=(idx_of(d, o2.name) - 30, bmid - 750)),
    dict(t=f"② {t_brk:%H:%M} 跌破开盘低点 {first_low:,.0f}\n之后一路下行，没有像样的反弹", xy=(idx_of(d, t_brk), first_low), xyt=(idx_of(d, t_brk) - 30, first_low - 900)),
    dict(t=f"③ 最后两小时再跌 {abs(drop2):.1%}\n全天最低 {lo2:,.0f}，收盘 {cl2:,.0f}", xy=(idx_of(d, day.Low.idxmin()), lo2), xyt=(idx_of(d, day.Low.idxmin()) + 8, lo2 - 150), ha="left"),
]
if len(nxt):
    notes.append(dict(t=f"④ 下一交易日开盘 {nxt.Open.iloc[0]:,.0f}\n回到支撑带上方", xy=(idx_of(d, nxt.index[0]), nxt.Open.iloc[0]),
                      xyt=(idx_of(d, nxt.index[0]) + 8, nxt.Open.iloc[0] + 450), ha="left"))
levels = [dict(kind="band", lo=blo, hi=bhi, text=f"支撑带 {blo:,.0f}–{bhi:,.0f}（指数 26,405–26,540 换算到期货）", tx=0, ty=blo - 20, ha="left", va="top"),
          dict(y=bmid, lw=1.4),
          dict(y=trend, color=MUTED, lw=1, ls=":", text=f"12 个月趋势翻空价位 ≈ {trend:,.0f}（指数 24,640，未触及）", tx=0, ty=trend + 15, ha="left")]
draw(d, f"纳指 100 期货 15 分钟K线：11 月 20 日跌破 {bmid:,.0f} 支撑带，全天最低比它再跌 {1 - lo2 / bmid:.1%}",
     "蓝=收涨、红=收跌；灰底=夜盘（美东 16:00–次日 9:30）。数据：Yahoo Finance NQ=F（纳指 100 期货主连）15 分钟线。指数点位按 11/19 收盘期现比例换算。",
     os.path.join(BASE, "docs", "img", "crash_20261120_nq.png"), levels, notes, (min(d.Low.min(), trend) - 400, d.High.max() + 300))
print("期现比例", round(r1, 4), round(r2, 4))
