import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
rd=lambda f: (lambda d: d.set_index(pd.to_datetime(d.index,utc=True).tz_convert("America/New_York")))(pd.read_csv(f,index_col=0))
D=rd("data/raw/hf/intraday_NDX_15m_nov20.csv"); Q=rd("data/raw/hf/intraday_QQQ_15m_nov20.csv")
d=D[(D.index>="2026-11-17")&(D.index<"2026-11-25")]; q=Q.reindex(d.index)
UP,DN,INK,MUTED,GRID,ACC="#2a78d6","#e34948","#0b0b0b","#898781","#e1e0d9","#6250d6"
fig,(ax,av)=plt.subplots(2,1,figsize=(13,7.2),sharex=True,gridspec_kw={"height_ratios":[3.2,1],"hspace":0.05})
fig.patch.set_facecolor("#fcfcfb"); N=len(d); x=np.arange(N)
for i,(o,h,l,c) in enumerate(d[["Open","High","Low","Close"]].values):
    col=UP if c>=o else DN; ax.vlines(i,l,h,color=col,lw=1); ax.add_patch(plt.Rectangle((i-0.32,min(o,c)),0.64,max(abs(c-o),3),color=col))
av.bar(x,q.Volume/1e6,color=[UP if c>=o else DN for o,c in zip(d.Open,d.Close)],width=0.64)
ax.axhspan(26405,26540,color=ACC,alpha=.18); ax.axhline(26482,color=ACC,lw=1.6,ls="--")
ax.text(0,26380,"支撑带 26,405–26,540：11/19 低点 26,482，4/21、4/23 低点",color=ACC,fontsize=10.5,va="top")
ax.axhline(26048,color=INK,lw=1,ls=":"); ax.text(0,25990,"11/20 开盘 15 分钟低点 26,048",color=INK,fontsize=9.5,va="top")
ax.axhline(24640,color=MUTED,lw=1,ls=":"); ax.text(0,24655,"12 个月趋势信号翻空价位 24,640（未触及）",color=MUTED,fontsize=9.5,va="bottom")
i20=[i for i,t in enumerate(d.index) if t.date()==pd.Timestamp("2026-11-20").date()]; ib=i20[0]
kw=dict(fontsize=10,color=INK,arrowprops=dict(arrowstyle="->",color=INK,lw=1))
ax.annotate("① 跳空低开 26,179，开盘就在支撑带下方\n比 11/19 收盘 26,517 低 1.3%",xy=(ib,26200),xytext=(ib-3,25700),ha="right",**kw)
ax.annotate("② 10:15 跌破开盘低点 26,048\n之后一路下行，没有像样的反弹",xy=(ib+3,25930),xytext=(ib-3,25200),ha="right",**kw)
ax.annotate("③ 最后两小时再跌 2.1%\n全天最低 24,910，收盘 25,029",xy=(i20[-1],24920),xytext=(i20[-1]+2,24760),ha="left",**kw)
ax.annotate("④ 下一交易日高开到 26,889\n回到支撑带上方",xy=(i20[-1]+1,26889),xytext=(i20[-1]+6,27400),ha="left",**kw)
bounds=[i for i in range(1,N) if d.index[i].date()!=d.index[i-1].date()]
for b in bounds:
    for a in (ax,av): a.axvline(b-0.5,color=GRID,lw=1)
starts=[0]+bounds; ends=bounds+[N]
ax.set_xticks([(s+e-1)/2 for s,e in zip(starts,ends)]); av.set_xticklabels([d.index[s].strftime("%m/%d") for s in starts])
for a in (ax,av):
    a.set_facecolor("#fcfcfb"); a.grid(axis="y",color=GRID,lw=.8); a.tick_params(colors=MUTED)
    for s in a.spines.values(): s.set_visible(False)
ax.set_xlim(-1,N); ax.set_ylim(24500,27850); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,p:f"{v:,.0f}"))
ax.set_title("纳指100 15 分钟K线：11 月 20 日跳空跌破 26,482 支撑带，全天比它再跌 5.5%",loc="left",fontsize=13,color=INK,pad=10)
av.set_ylabel("QQQ 成交量\n（百万股）",color=MUTED,fontsize=9.5)
fig.text(0.01,0.005,"蓝=收涨、红=收跌。数据：Yahoo Finance 15 分钟线。12 个月趋势价位 = 252 个交易日前的收盘价。",fontsize=9,color=MUTED)
fig.savefig("reports/2026-11-20_跌破点位_15分钟K线.png",dpi=150,bbox_inches="tight",facecolor=fig.get_facecolor())
