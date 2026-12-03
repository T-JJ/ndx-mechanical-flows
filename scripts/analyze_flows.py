"""“机械性资金”四部分分析 → docs/flows/data/{home,pension,quant,buyback,fms}.json
每部分：结论（短句，数据驱动）、图表数据、分析表、数据详情。"""
import os, sys, json, math, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, PROC, DOCS

FL = os.path.join(RAW, "flows")
HF = os.path.join(PROC, "hf")
OUT = os.path.join(DOCS, "flows", "data")
os.makedirs(OUT, exist_ok=True)


def r(x, n=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), n)


def dump(name, obj):
    def fix(o):
        if isinstance(o, dict): return {str(k): fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [fix(v) for v in o]
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, (np.floating, float)): return r(o, 4)
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, (pd.Timestamp, dt.date)): return str(o)[:10]
        return o
    json.dump(fix(obj), open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8"),
              ensure_ascii=False, separators=(",", ":"))


mk = pd.read_csv(os.path.join(FL, "market_flows.csv"), index_col="date")
mk.index = pd.to_datetime(mk.index)
ndx = mk["close"]
ASOF = mk.index[-1]
ret = ndx.pct_change()


def yi(x):  # 美元 → 亿美元
    return None if x is None or pd.isna(x) else x / 1e8


def fwd_ret(s, day, n):
    i = s.index.get_loc(day); j = min(i + n, len(s) - 1)
    return s.iloc[j] / s.iloc[i] - 1


HZ = [("短期", "1 个月", 21, 20), ("中期", "3 个月", 63, 60), ("长期", "1 年", 252, 200)]


def cta_signal(c):
    """三档趋势、每档“动量 + 均线”两个信号的平均：−1 全空，+1 全多。"""
    sig = []
    for _, _, n, m in HZ:
        sig.append(np.sign(c - c.shift(n))); sig.append(np.sign(c - c.rolling(m).mean()))
    return pd.concat(sig, axis=1).mean(axis=1)


def sys_series():
    """每天的量化资金状态：波动率控制仓位、CTA 信号、杠杆 ETF 收盘调仓（亿美元）、纳指波动率指数 VXN。"""
    c = ndx; lr = np.log(c).diff()
    expo = (0.15 / (pd.concat([lr.rolling(21).std(), lr.rolling(63).std()], axis=1).max(axis=1) * np.sqrt(252))).clip(upper=1.5)
    cta = cta_signal(c)
    lev = pd.read_csv(os.path.join(HF, "hf_lev_etf_daily.csv"), parse_dates=["date"])
    piv = lev.pivot_table(index="date", columns="ticker", values="aum")
    L = lev.groupby("ticker")["leverage"].first()
    reb = (piv.shift(1) * L * (L - 1)).sum(axis=1, min_count=1) * ret.reindex(piv.index) / 1e8
    hm = pd.read_csv(os.path.join(HF, "hf_market_daily.csv"), index_col="date", parse_dates=True)
    return pd.DataFrame(dict(ret=ret, expo=expo, d_expo=expo.diff(), cta=cta, lev=reb.reindex(c.index), vxn=hm["vxn_close"].reindex(c.index)))


# 大跌季度的背景和分析（历史事件，手写；数字来自下面的逐日数据）
CASES = {
    "2008Q1": dict(
        what="贝尔斯登濒临倒闭，3 月 16 日被摩根大通接手。",
        why="季末两天纳指基本持平（+0.2%）。新季度第一天（4/1）瑞银公布巨额减记并增资、雷曼完成融资，市场认为最坏的时候过去了，纳指单日 +4.1%。"
            "养老金约 204 亿美元的买盘和这次反弹方向一致，但当天的大涨主要来自消息。"),
    "2008Q3": dict(
        what="9 月 15 日雷曼破产；9 月 29 日美国众议院否决 7000 亿美元救市法案，纳指单日 −10.5%，次日反弹 +6.6%。",
        why="最后两天合计 −4.6%，完全由国会投票这条消息决定。按模型，9/29 波动率控制仓位一天降了约 11 个百分点，是当天卖压的一部分；"
            "养老金约 133 亿美元的买盘相比之下很小。10 月 3 日救市法案通过，但市场继续下跌，新季度前三天 −7.8%：危机还没到底，季末买盘挡不住。"),
    "2008Q4": dict(
        what="雷曼破产后的全面金融危机，纳指当季 −24%，11 月 20 日跌到当时的低点。",
        why="季末两天 +3.3%，新年第一个交易日再涨 4.3%。这时波动率控制模型仓位只剩 23%，量化资金基本卖完，卖盘枯竭；"
            "养老金约 451 亿美元的买盘和年初新资金一起出现，与反弹同步。这是 9 次里养老金“托底”最明显的一次。"),
    "2009Q1": dict(
        what="3 月 9 日金融危机见底，之后快速反弹。标普当季 −11.7%，纳指反而 +2.1%。",
        why="按标普算养老金要买 134 亿美元，但纳指当季已经涨了，纳指成分股实际被买的更少。3 月 30 日美国政府否决通用和克莱斯勒的重组方案，纳指 −2.5%，"
            "最后两天合计 −1.2%。4 月 2 日 G20 峰会和会计准则放宽（按市值计价规则）带动大涨，新季度前三天 +6.4%。这一次决定方向的是政策消息。"),
    "2010Q2": dict(
        what="希腊债务危机爆发，5 月 6 日美股“闪崩”，纳指当季 −11.2%。",
        why="6 月 29 日中国经济数据下修、美国消费者信心大跌，市场担心经济二次探底，纳指 −3.9%，最后两天合计 −5.3%，是 9 次里最差的。"
            "季末收盘就是当季最低点，7 月初见底后才反弹。季末买盘没能挡住这轮下跌，只是出现在底部附近。"),
    "2011Q3": dict(
        what="8 月 5 日标普下调美国国债评级，8 月 8 日纳指 −6.1%；之后欧债危机反复。",
        why="9 月 30 日、10 月 3 日连续大跌（希腊表示达不到减赤目标），最后两天 −3.7%。10 月 4 日尾盘传出欧盟考虑注资银行，纳指当天由跌转涨 +2.1%，此后进入反弹。"
            "这段时间杠杆 ETF 每天调仓只有 2 亿美元左右，影响很小；决定方向的是欧洲的消息。"),
    "2018Q4": dict(
        what="美联储 12 月 19 日继续加息，并表示缩表“自动进行”，纳指当季 −17%，12 月 24 日跌到低点。",
        why="12 月 26 日纳指单日 +6.2%，当时不少交易员认为年末养老金买入的预期是原因之一。真正的季末两天（12/28、12/31）合计只涨 0.7%，"
            "说明买盘可能提前到了圣诞节后。新年第 2 个交易日苹果下调营收预期，纳指 −3.4%，杠杆 ETF 收盘卖约 11 亿美元；第二天鲍威尔说加息可以“耐心”，纳指 +4.5%。"),
    "2020Q1": dict(
        what="新冠疫情暴发，3 月 16 日纳指单日 −12.2%，3 月 23 日见底；美联储宣布无限量宽松后，3 月 24 日 +7.8%。",
        why="这是模型估算买入最多的一次（594 亿美元，纳指成分股约 250 亿），当时华尔街也普遍预期季末有大额养老金买盘。最后两天合计 +3.0%，3 月 30 日涨 4%。"
            "这时波动率控制模型仓位只剩 16%，量化资金早已卖完，养老金买盘和底部反弹叠加。但新季度第一天（4/1）纳指又跌 4.2%，杠杆 ETF 收盘卖约 19 亿美元："
            "季末买盘一结束，市场又回到由疫情消息主导。"),
    "2022Q2": dict(
        what="通胀创 40 年新高，美联储 6 月 15 日加息 0.75 个百分点，纳指当季 −22.5%。",
        why="最后两天 −1.2%，其中 6 月 30 日杠杆 ETF 收盘卖约 17 亿美元；CTA 四个周期信号全空，量化资金一直在卖。7 月初转涨，新季度前三天 +3.0%，"
            "杠杆 ETF 跟着买回约 38 亿美元。养老金约 352 亿美元的买盘方向向上，但被持续的加息预期盖过。"),
}


WD = "一二三四五六日"


def nyse_holidays(year):
    """纽交所休市日（只列和季末前后相关的）。"""
    from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, GoodFriday, USMartinLutherKingJr, USPresidentsDay,
                                        USMemorialDay, USLaborDay, USThanksgivingDay, nearest_workday, sunday_to_monday)
    class Cal(AbstractHolidayCalendar):
        rules = [Holiday("元旦", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay, GoodFriday,
                 USMemorialDay, Holiday("六月节", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
                 Holiday("独立日", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
                 Holiday("圣诞节", month=12, day=25, observance=nearest_workday)]
    return set(Cal().holidays(f"{year}-01-01", f"{year + 1}-01-31"))


def quarter_timeline(qend, est, est_ndx):
    """本季末养老金调仓时间表：日期按纽约时间，同时给出北京时间。"""
    hol = nyse_holidays(qend.year) | nyse_holidays(qend.year - 1)
    days = [d for d in pd.bdate_range(qend - pd.Timedelta(days=40), qend + pd.Timedelta(days=15)) if d not in hol]
    last = [d for d in days if d <= qend]; nxt = [d for d in days if d > qend]
    m = qend.month
    tf = pd.Timestamp(qend.year, m, 15); tf += pd.Timedelta(days=(4 - tf.weekday()) % 7)
    if tf in hol: tf -= pd.Timedelta(days=1)

    def bj(d, hm):
        t = pd.Timestamp(f"{d.date()} {hm}").tz_localize("America/New_York").tz_convert("Asia/Shanghai")
        return f"{t.month}/{t.day}（周{WD[t.weekday()]}）{t:%H:%M}"

    def ds(d): return f"{d.month}/{d.day}（周{WD[d.weekday()]}）"
    act = "买" if est < 0 else "卖"
    rows = [dict(when=f"{ds(qend - pd.Timedelta(days=10))}前后", bj="—", what="投行发布季末养老金调仓估算",
                 how="高盛等通常在季末前一周左右发估算，Reuters、彭博、华尔街见闻会报道，可和本页数字对照")]
    what_tf = "四巫日" + ("，纳指年度调仓生效" if m == 12 else "，标普和纳指季度调整生效")
    rows.append(dict(when=f"{ds(tf)} 16:00 收盘", bj=bj(tf, "16:00"), what=what_tf,
                     how="期权、期货集中到期，指数基金集中换仓，成交放大；和养老金无关，但在同一段时间，会叠加"))
    # 季末前后的休市和提前收盘
    for d in sorted(hol):
        if qend - pd.Timedelta(days=15) <= d <= qend + pd.Timedelta(days=8):
            rows.append(dict(when=f"{ds(d)}", bj="—", what="美股休市", how="假期前后成交清淡，同样的金额对价格影响更大"))
    early = []
    for d in days:
        if d.month == 12 and d.day == 24: early.append(d)
        if d.month == 7 and d.day == 3: early.append(d)
        if d.month == 11 and d.weekday() == 4 and (d - pd.Timedelta(days=1)) in hol: early.append(d)
    for d in early:
        if qend - pd.Timedelta(days=15) <= d <= qend:
            rows.append(dict(when=f"{ds(d)} 13:00", bj=bj(d, "13:00"), what="美股提前收盘", how="交易时间短、成交更少"))
    w0 = last[-15] if len(last) >= 15 else last[0]
    rows.append(dict(when=f"{ds(w0)}–{ds(last[-3])}", bj="对应次日凌晨", what="部分养老金提前分批调",
                     how="按偏离阈值调的计划可能更早动手，金额分散，不容易看出来"))
    rows.append(dict(when=f"{ds(last[-2])}、{ds(last[-1])}", bj=f"{bj(last[-2], '16:00')}、{bj(last[-1], '16:00')} 收盘",
                     what="最集中的两天", how=f"估算{act}约 {abs(est)/1e8:.0f} 亿美元股票（纳指成分股约 {abs(est_ndx)/1e8:.0f} 亿），大量挂在收盘集合竞价"))
    if m == 12:
        rows.append(dict(when=f"{ds(last[-1])} 14:00", bj=bj(last[-1], "14:00"), what="债市提前收盘",
                         how=f"按行业协会惯例年末最后一天债市下午 2 点收盘，{'卖债' if est < 0 else '买债'}那一边要在这之前做完"))
    rows.append(dict(when=f"{ds(last[-1])} 15:30–16:00", bj=f"{bj(last[-1], '15:30')}–{bj(last[-1], '16:00')[-5:]}",
                     what="最关键的半小时", how="2024 年 3 月季末，尾盘半小时流出约 53 亿美元；没有消息却突然拉升或砸盘，多半是这笔钱"))
    rows.append(dict(when=f"{ds(nxt[0])}–{ds(nxt[2])}", bj="对应次日凌晨", what="新季度前三个交易日",
                     how="部分计划延迟调仓，加上新季度新资金；季末托起来的价格如果马上回落，说明只是资金推动"))
    import re

    def key(r):
        mo, dd = map(int, re.match(r"(\d+)/(\d+)", r["when"]).groups())
        y = qend.year + (1 if mo < qend.month - 2 else 0)
        hm = re.search(r"(\d\d):(\d\d)", r["when"])
        return (y, mo, dd, hm.group(0) if hm else "00:00")
    return sorted(rows, key=key)


IMPACT_LO, IMPACT_HI = 0.03, 0.08  # 占季末两天纳指成分股成交额：<3% 看不出；3%~8% 可能影响尾盘；≥8% 可能明显


def impact_word(sh, buy):
    if sh < IMPACT_LO: return "预计不会产生明显影响"
    if sh < IMPACT_HI: return "可能影响季末尾盘，但改变不了趋势"
    return f"可能对股市形成明显{'支撑' if buy else '压力'}"


def gap_conclusion(D, C):
    """季末前股债差距拉大到多少会影响季末行情、怎么影响（按今天的成交量和价格每天重算）。"""
    N = D["need"]
    def f(bmv, th): return next((x for x in N if x.get("bmv") == bmv and x.get("th") == th), None)
    n3, n8, n3b = f(0.0, IMPACT_LO), f(0.0, IMPACT_HI), f(0.02, IMPACT_LO)
    zero = next((x for x in N if x.get("kind") == "zero"), {}); up3 = next((x for x in N if x.get("kind") == "up3"), {})
    tl = next((x for x in D["timeline"] if x["what"] == "最关键的半小时"), None)
    qe = pd.Timestamp(P_QEND_LABEL(D["q"]))
    t = f"到 {qe.month}/{qe.day} 季末，"
    if n3 and n3.get("smv") is not None:
        t += (f"股市要在现在基础上再跌约 {abs(n3['smv']):.0%}（标普本季累计约 {n3['rs']:+.0%}，股债差距约 {abs(n3['gap'])*100:.0f} 个百分点，纳指大致在 {C*(1+n3['smv']):,.0f} 附近），"
              f"养老金买盘才会占到季末两天成交的 {IMPACT_LO:.0%} 以上，尾盘才看得出来")
        if n3b and n3b.get("smv") is not None:
            t += f"（债券同时因避险上涨 2% 的话，股市再跌约 {abs(n3b['smv']):.0%} 就够）"
        t += "；"
    if n8 and n8.get("smv") is not None:
        t += f"要形成明显支撑（{IMPACT_HI:.0%} 以上），股市要再跌约 {abs(n8['smv']):.0%}，相当于暴跌。"
    t += ("<b>怎么影响：</b>“卖债买股”的买单集中在季末最后一天收盘前半小时" + (f"（北京时间 {tl['bj']}）" if tl else "") +
          "，尾盘会被托起；新季度头几天这股买盘消失，容易回落。")
    if zero.get("smv") is not None:
        t += f"反过来，股市如果反弹约 {zero['smv']:.0%} 以上，养老金就不用调"
        if up3.get("smv") is not None:
            t += f"；反弹约 {up3['smv']:.0%} 以上会转为卖股票，季末尾盘承压"
        t += "。"
    return t


def P_QEND_LABEL(q):
    y, n = int(q[:4]), int(q[-1])
    return pd.Timestamp(y, n * 3, 1) + pd.offsets.MonthEnd(0)


def pension_detail(z, p, k, ndx_share, vol7):
    """当前季度的明细：买卖多少、按类型拆分、买哪些股票、卖哪些债券、情景、时间表。"""
    zl = z.iloc[-1]
    cur = p.iloc[-1]
    est, est_ndx = cur.est, cur.est_ndx
    act_s = "买入" if est < 0 else "卖出"; act_b = "卖出" if est < 0 else "买入"
    amt = abs(est)
    # 按养老金类型拆：各类的“满额调仓”与 E·B/(E+B) 成正比
    E_p, B_p = zl.private_equity, zl.private_debt
    E_s = zl.sl_equity + zl.fed_equity; B_s = zl.pension_debt - zl.private_debt
    t_p, t_s = E_p * B_p / (E_p + B_p), E_s * B_s / (E_s + B_s)
    sub = [dict(g="企业（私人）养老金", eq=E_p / 1e12, debt=B_p / 1e12, w=E_p / (E_p + B_p), share=t_p / (t_p + t_s), amt=amt * t_p / (t_p + t_s) / 1e8,
                note="很多已做“负债匹配”，债券多为长期国债和长期公司债"),
           dict(g="州、地方和联邦政府养老金", eq=E_s / 1e12, debt=B_s / 1e12, w=E_s / (E_s + B_s), share=t_s / (t_s + t_p), amt=amt * t_s / (t_p + t_s) / 1e8,
                note="股票比例更高，债券更接近综合债券指数")]
    # 股票：纳指部分按美国养老金 13F 持仓比例分到个股
    wp = os.path.join(FL, "pension_ndx_weights.csv")
    stocks, w_period, n_filers, top10 = [], None, None, None
    if os.path.exists(wp):
        w = pd.read_csv(wp)
        w_period, n_filers = str(w.period.iloc[0]), int(w.n_filers.iloc[0])
        top = w.head(25)
        for _, x in top.iterrows():
            b = abs(est_ndx) * x.weight
            stocks.append(dict(t=x.ticker, name=x["name"], w=x.weight, amt=b / 1e8, adv=x.adv / 1e8 if not pd.isna(x.adv) else None,
                               pct=b / x.adv if x.adv and not pd.isna(x.adv) else None))
        top10 = w.head(10).weight.sum()
        rest = w.iloc[25:]
        stocks.append(dict(t="其他", name=f"其余 {len(rest)} 只纳指成分股", w=rest.weight.sum(), amt=abs(est_ndx) * rest.weight.sum() / 1e8, adv=None, pct=None))
    # 债券：按养老金债券持仓的种类比例
    other = zl.pension_debt - zl.debt_tsy - zl.debt_agency - zl.debt_corp
    bonds = [dict(g="美国国债", v=zl.debt_tsy, how="企业养老金多为 10 年以上长期国债（含本金分离债）；公共养老金多为中期国债。很多大机构先用国债期货快速调整，再慢慢换现货"),
             dict(g="机构债和抵押贷款支持证券（MBS）", v=zl.debt_agency, how="主要是房利美、房地美、吉利美发行的 MBS，多在公共养老金的综合债券组合里"),
             dict(g="公司债和外国债", v=zl.debt_corp, how="以投资级公司债为主，企业养老金偏长期限（10 年以上）"),
             dict(g="其他（市政债等）", v=other, how="占比很小")]
    tb = sum(x["v"] for x in bonds)
    for x in bonds:
        x["share"] = x["v"] / tb; x["amt"] = amt * x["v"] / tb / 1e8; x["hold"] = x.pop("v") / 1e12
    # 情景：离季末还有一段时间，股市再涨跌会怎样
    def est_at(smv, bmv):
        rs2 = (1 + cur.rs) * (1 + smv) - 1; rb2 = (1 + cur.rb) * (1 + bmv) - 1
        full2 = cur.full_E0 * (1 + rs2) - cur.w0 * (cur.full_E0 * (1 + rs2) + cur.full_B0 * (1 + rb2))
        return rs2, rb2, -full2 * k  # 正 = 买股票
    scen = []
    for smv in [-0.15, -0.10, -0.05, -0.03, 0.0, 0.03, 0.05, 0.10]:
        row = dict(mv=smv)
        for j, bmv in enumerate([0.0, 0.02, 0.04]):
            rs2, rb2, e2 = est_at(smv, bmv)
            row[f"est{j}"] = e2 / 1e8; row[f"ndx{j}"] = e2 * ndx_share / 1e8; row[f"sh{j}"] = abs(e2 * ndx_share) / (2 * vol7)
            if j == 0: row["rs"] = rs2; row["gap"] = rs2 - rb2
        scen.append(row)
    # 要拉开多少，纳指部分才到两天成交的 3% 和 8%（债券不动 / 债券同时涨 2%）
    need = []
    for bmv in [0.0, 0.02]:
        for th in [IMPACT_LO, IMPACT_HI]:
            hit = None
            for i in range(0, 81):
                smv = -i * 0.005
                rs2, rb2, e2 = est_at(smv, bmv)
                if e2 > 0 and e2 * ndx_share / (2 * vol7) >= th:
                    hit = dict(bmv=bmv, th=th, smv=smv, rs=rs2, gap=rs2 - rb2, est=e2 / 1e8, ndx=e2 * ndx_share / 1e8); break
            need.append(hit or dict(bmv=bmv, th=th, smv=None))
    zero = None; up3 = None
    for i in range(0, 121):
        smv = i * 0.005
        rs2, rb2, e2 = est_at(smv, 0.0)
        if zero is None and e2 <= 0: zero = dict(smv=smv, rs=rs2)
        if e2 < 0 and abs(e2 * ndx_share) / (2 * vol7) >= IMPACT_LO:
            up3 = dict(smv=smv, rs=rs2, gap=rs2 - rb2, est=e2 / 1e8); break
    need.append(dict(kind="zero", **(zero or {}))); need.append(dict(kind="up3", **(up3 or {})))
    qend = pd.Timestamp(P_QEND(cur))
    return dict(q=cur.label, rs=cur.rs, rb=cur.rb, gap=cur.rs - cur.rb, est=est / 1e8, est_ndx=est_ndx / 1e8, act_s=act_s, act_b=act_b,
                stock_amt=amt / 1e8, bond_amt=amt / 1e8, ndx_amt=abs(est_ndx) / 1e8, other_amt=(amt - abs(est_ndx)) / 1e8,
                top10=top10, ndx_share=ndx_share, k=k, z_asof=f"{z.index[-1].year}Q{z.index[-1].quarter}", subs=sub, stocks=stocks, w_period=w_period,
                n_filers=n_filers, bonds=bonds, scen=scen, need=need, volq=vol7 / 1e8, share2=abs(est_ndx) / vol7 / 2,
                lo=IMPACT_LO, hi=IMPACT_HI, timeline=quarter_timeline(qend, est, est_ndx))


def bond_history(z):
    """养老金持有的债券按种类的历史（季度，万亿美元和占比），全部养老金和企业养老金两组。"""
    zz = z[z.index >= "2000-01-01"]
    out = dict(all=[], priv=[])
    for i, x in zz.iterrows():
        q = f"{i.year}Q{i.quarter}"
        o = x.pension_debt - x.debt_tsy - x.debt_agency - x.debt_corp
        out["all"].append(dict(q=q, total=x.pension_debt / 1e12, tsy=x.debt_tsy / 1e12, agency=x.debt_agency / 1e12, corp=x.debt_corp / 1e12, other=o / 1e12,
                               s_tsy=x.debt_tsy / x.pension_debt, s_agency=x.debt_agency / x.pension_debt, s_corp=x.debt_corp / x.pension_debt, s_other=o / x.pension_debt))
        po = x.private_debt - x.private_tsy - x.private_agency - x.private_corp
        out["priv"].append(dict(q=q, total=x.private_debt / 1e12, tsy=x.private_tsy / 1e12, agency=x.private_agency / 1e12, corp=x.private_corp / 1e12, other=po / 1e12,
                                s_tsy=x.private_tsy / x.private_debt, s_agency=x.private_agency / x.private_debt, s_corp=x.private_corp / x.private_debt, s_other=po / x.private_debt))
    # 结论：和 10 年前、20 年前同一季度比
    a = out["all"]; now = a[-1]
    def ago(n):
        tq = f"{int(now['q'][:4]) - n}{now['q'][4:]}"
        return next((r for r in a if r["q"] == tq), None)
    c = []
    for n in (10, 20):
        r = ago(n)
        if r:
            c.append(f"和 {r['q'][:4]} 年同期比：国债占比 {r['s_tsy']:.0%} → {now['s_tsy']:.0%}，机构债和 MBS {r['s_agency']:.0%} → {now['s_agency']:.0%}，公司债和外国债 {r['s_corp']:.0%} → {now['s_corp']:.0%}。")
    pr = out["priv"]; p0 = next((r for r in pr if r["q"] == f"{int(now['q'][:4]) - 20}{now['q'][4:]}"), None)
    if p0:
        c.append(f"企业养老金：20 年里国债 {p0['s_tsy']:.0%} → {pr[-1]['s_tsy']:.0%}，MBS {p0['s_agency']:.0%} → {pr[-1]['s_agency']:.0%}，公司债 {p0['s_corp']:.0%} → {pr[-1]['s_corp']:.0%}。"
                 "常见解释是企业养老金为了匹配长期负债（负债驱动投资），多买长期国债，少买 MBS。")
    r20 = ago(20)
    if r20:
        ch = {"国债": now["s_tsy"] - r20["s_tsy"], "机构债和 MBS": now["s_agency"] - r20["s_agency"], "公司债和外国债": now["s_corp"] - r20["s_corp"]}
        up = max(ch, key=ch.get); dn = min(ch, key=ch.get)
        c.insert(0, f"偏好有变化：过去 20 年养老金债券里，{up}的比重上升最多（{ch[up]*100:+.0f} 个百分点），{dn}下降最多（{ch[dn]*100:+.0f} 个百分点）。")
    i_max = max(range(len(a)), key=lambda i: a[i]["s_tsy"]); i_min = min(range(len(a)), key=lambda i: a[i]["s_tsy"])
    c.append(f"国债占比最低是 {a[i_min]['q']}（{a[i_min]['s_tsy']:.0%}），最高是 {a[i_max]['q']}（{a[i_max]['s_tsy']:.0%}）。")
    out["concl"] = c
    out["asof"] = now["q"]
    return out


def P_QEND(row):
    y, q = int(row.label[:4]), int(row.label[-1])
    return pd.Timestamp(y, q * 3, 1) + pd.offsets.MonthEnd(0)


# ---------------------------------------------------------------- 1 养老金
def pension():
    z = pd.read_csv(os.path.join(FL, "z1_pension.csv"))
    z["q_end"] = pd.to_datetime(z["q_end"])
    z = z.dropna(subset=["pension_equity", "pension_debt"]).set_index("q_end")
    for c in z.columns: z[c] = z[c] * 1e6  # 百万 → 美元
    spx, agg = mk["spx"].dropna(), mk["agg_tr"].dropna()

    def qret(s, a, b):
        x = s[s.index <= a]; y = s[s.index <= b]
        return y.iloc[-1] / x.iloc[-1] - 1 if len(x) and len(y) else np.nan

    gm = pd.DataFrame(json.load(open(os.path.join(DOCS, "data", "group_metrics.json"), encoding="utf-8")))
    inst = gm[(gm.type == "institution") & (gm.tier == "全部")].set_index("q")
    ndx_share = float(inst["ndx_weight"].iloc[-1])

    qe = pd.date_range("2004-03-31", ASOF + pd.offsets.QuarterEnd(0), freq="QE")
    rows = []
    for q in qe:
        prev = q - pd.offsets.QuarterEnd(1)
        hold = z[z.index <= prev]
        if not len(hold): continue
        h = hold.iloc[-1]
        lag = (prev - hold.index[-1]).days > 10  # 持仓数据还没出来，用最近一期按行情推算
        end = min(q, ASOF)
        rs, rb = qret(spx, prev, end), qret(agg, prev, end)
        E0, B0 = h["pension_equity"], h["pension_debt"]
        if lag:
            E0 *= 1 + qret(spx, hold.index[-1], prev); B0 *= 1 + qret(agg, hold.index[-1], prev)
        w0 = E0 / (E0 + B0)
        E1, B1 = E0 * (1 + rs), B0 * (1 + rb)
        full = E1 - w0 * (E1 + B1)  # 正 = 要卖股票
        rows.append(dict(q=q, label=f"{q.year}Q{q.quarter}", rs=rs, rb=rb, w0=w0, full=full, full_E0=E0, full_B0=B0, partial=q > ASOF))
    p = pd.DataFrame(rows).set_index("q")
    # 用高盛公开估算校准“实际参与比例”（不是每家都满额、按季调仓）
    gs = {"2024Q1": 32e9, "2025Q2": 28e9, "2026Q3": 22e9}  # 2026Q3 取季度部分（另有月度 110 亿）
    pl = p.set_index("label")
    ratios = [gs[k] / pl.loc[k, "full"] for k in gs if k in pl.index and pl.loc[k, "full"] > 0]
    k = float(np.median(ratios)) if ratios else 0.12
    p["est"] = p["full"] * k
    p["est_ndx"] = p["est"] * ndx_share
    hm = pd.read_csv(os.path.join(HF, "hf_market_daily.csv"), index_col="date", parse_dates=True)
    vol2 = (hm["cons_dollar_vol"].rolling(60).mean() * 2).dropna()

    def last2(q):
        d = ndx.index[ndx.index <= q]
        if len(d) < 4 or q > ASOF: return np.nan, np.nan
        e, s = d[-1], d[-3]
        nxt = ndx.index[ndx.index > q][:3]
        return ndx[e] / ndx[s] - 1, (ndx[nxt[-1]] / ndx[e] - 1) if len(nxt) == 3 else np.nan

    lr = [last2(q) for q in p.index]
    p["ret_last2"] = [a for a, b in lr]; p["ret_next3"] = [b for a, b in lr]
    p["impact"] = [p.loc[q, "est_ndx"] / vol2[vol2.index <= q].iloc[-1] if len(vol2[vol2.index <= q]) else np.nan for q in p.index]
    base2 = (ndx / ndx.shift(2) - 1)[ndx.index >= "2004-01-01"].mean()
    done = p[~p.partial].dropna(subset=["ret_last2"])
    sell, buy = done[done.est > 0], done[done.est < 0]
    big_sell = done[done.est >= done.est.quantile(0.8)]
    big_buy = done[done.est <= done.est.quantile(0.2)]
    ev = [dict(g="任意两天（对照）", n=None, last2=base2, next3=None)]
    for g, x in [("估算要卖股票的季末", sell), ("估算要买股票的季末", buy),
                 ("卖得最多的 20% 季末", big_sell), ("买得最多的 20% 季末", big_buy)]:
        ev.append(dict(g=g, n=len(x), last2=x.ret_last2.mean(), next3=x.ret_next3.mean(), up=(x.ret_last2 > 0).mean()))

    def bucket(x):
        return "大涨（>8%）" if x > .08 else "上涨（0~8%）" if x > 0 else "下跌（0~-8%）" if x > -.08 else "大跌（<-8%）"
    done = done.assign(b=done.rs.apply(bucket))
    bull = []
    for b in ["大涨（>8%）", "上涨（0~8%）", "下跌（0~-8%）", "大跌（<-8%）"]:
        x = done[done.b == b]
        bull.append(dict(g=b, n=len(x), est=yi(x.est.mean()), last2=x.ret_last2.mean()))
    # 大跌季度逐个看：季末前两天 + 新季度前三天的逐日数据
    ss = sys_series()
    crash = []
    for q, x in done[done.rs < -0.08].iterrows():
        pq = q - pd.offsets.QuarterEnd(1)
        d5 = ndx.index[ndx.index <= q][-2:].append(ndx.index[ndx.index > q][:3])
        qr = ndx[d5[1]] / ndx[ndx.index <= pq].iloc[-1] - 1
        days = [dict(date=dd, tag="季末" if dd <= q else "新季度", ret=ss.ret[dd], expo=ss.expo[dd], d_expo=ss.d_expo[dd],
                     cta=ss.cta[dd], lev=ss.lev[dd], vxn=ss.vxn[dd]) for dd in d5]
        cs = CASES.get(x.label, {})
        crash.append(dict(q=x.label, rs=x.rs, ndx_q=qr, est=yi(x.est), est_ndx=yi(x.est_ndx), last2=x.ret_last2, next3=x.ret_next3,
                          expo=ss.expo[d5[1]], cta=ss.cta[d5[1]], what=cs.get("what", ""), why=cs.get("why", "暂无文字分析。"), days=days))
    cv = hm["cons_dollar_vol"].dropna()
    vol7 = float(cv.tail(7).mean())
    # 季末最后两天的成交，相对前 3 个月平均的比例（按季末月份取历史中位数；12 月因假期明显偏低）
    qm = (ASOF + pd.offsets.QuarterEnd(0)).month
    rr = []
    for qe_ in pd.date_range("2011-03-31", ASOF, freq="QE"):
        if qe_.month != qm: continue
        x = cv[cv.index <= qe_]
        if len(x) > 70: rr.append(x.tail(2).mean() / x.iloc[-62:-2].mean())
    qe_ratio = float(np.median(rr)) if rr else 1.0
    volq = vol7 * qe_ratio
    detail = pension_detail(z, p, k, ndx_share, volq)
    detail.update(vol7=vol7 / 1e8, qe_ratio=qe_ratio, bonds_hist=bond_history(z))
    inst_f = inst.dropna(subset=["flow_pct"])[["flow_pct", "ret"]].reset_index()
    corr13 = float(inst_f["flow_pct"].corr(inst_f["ret"])) if len(inst_f) > 4 else None
    zl = z.iloc[-1]
    cur = p.iloc[-1]
    mkt_cap = zl["us_equity_total"]
    concl = [
        f"美国养老金约 {zl['pension_total']/1e12:.1f} 万亿美元，直接持股 {zl['pension_equity']/1e12:.1f} 万亿，其中纳指成分股约 {zl['pension_equity']*ndx_share/1e12:.1f} 万亿。",
        f"本季到 {ASOF:%m/%d}，股票 {cur.rs:+.1%}、债券 {cur.rb:+.1%}，估算季末要{'卖' if cur.est > 0 else '买'}约 {abs(cur.est)/1e8:.0f} 亿美元股票"
        f"（同时{'买' if cur.est > 0 else '卖'}出等量债券），其中纳指成分股约 {abs(cur.est_ndx)/1e8:.0f} 亿。"
        f"纳指成分股近 7 个交易日平均每天成交约 {vol7/1e8:,.0f} 亿美元，这笔钱只占一天成交的 {abs(cur.est_ndx)/vol7:.1%}；"
        f"季末最后两天成交通常只有平时的 {qe_ratio:.0%}，按此算约占那两天成交的 {abs(cur.est_ndx)/volq/2:.1%}，"
        + impact_word(abs(cur.est_ndx) / volq / 2, cur.est < 0) + "。",
        gap_conclusion(detail, ndx.iloc[-1]),
    ]
    hist = [dict(q=x.label, rs=x.rs, rb=x.rb, w0=x.w0, full=yi(x.full), est=yi(x.est), est_ndx=yi(x.est_ndx),
                 impact=x.impact, last2=x.ret_last2, next3=x.ret_next3, partial=bool(x.partial))
            for _, x in p.iterrows()]
    comp = [dict(q=f"{i.year}Q{i.quarter}", equity=x.pension_equity / 1e12, funds=x.pension_fund_shares / 1e12,
                 debt=x.pension_debt / 1e12,
                 other=(x.pension_total - x.pension_equity - x.pension_fund_shares - x.pension_debt) / 1e12)
            for i, x in z[z.index >= "2000-01-01"].iterrows()]
    sizes = dict(total=zl.pension_total / 1e12, equity=zl.pension_equity / 1e12, funds=zl.pension_fund_shares / 1e12,
                 debt=zl.pension_debt / 1e12, private=zl.private_db_dc_total / 1e12, state=zl.state_local_total / 1e12,
                 federal=zl.federal_total / 1e12, ndx_share=ndx_share, ndx_equity=zl.pension_equity * ndx_share / 1e12,
                 asof=f"{z.index[-1].year}Q{z.index[-1].quarter}", us_equity=mkt_cap / 1e12,
                 pen_share=zl.pension_equity / mkt_cap)
    gs_tab = [dict(q=k2, gs=v / 1e8, full=yi(pl.loc[k2, "full"]) if k2 in pl.index else None) for k2, v in gs.items()]
    out = dict(asof=ASOF, concl=[c for c in concl if c], sizes=sizes, comp=comp, hist=hist, k=k, gs=gs_tab, events=ev,
               bull=bull, crash=crash, detail=detail, inst13f=dict(rows=inst_f.to_dict("records"), corr=corr13),
               current=dict(q=cur.label, rs=cur.rs, rb=cur.rb, est=yi(cur.est), est_ndx=yi(cur.est_ndx), impact=cur.impact,
                            qend=str((ASOF + pd.offsets.QuarterEnd(0)).date())))
    dump("pension", out)
    return out


# ---------------------------------------------------------------- 2 量化与做市商
def quant():
    d = mk[mk.index >= "1990-01-01"].copy()
    lr = np.log(d.close).diff()
    rv21 = lr.rolling(21).std() * np.sqrt(252)
    rv63 = lr.rolling(63).std() * np.sqrt(252)
    TARGET = 0.15
    expo = (TARGET / pd.concat([rv21, rv63], axis=1).max(axis=1)).clip(upper=1.5)
    d["rv21"], d["expo"] = rv21, expo
    d["d_expo"] = expo.diff()
    dret = d.close.pct_change()

    def scen(x):
        l2 = pd.concat([lr.iloc[-62:], pd.Series([math.log(1 + x)])], ignore_index=True)
        v21, v63 = l2.iloc[-21:].std() * math.sqrt(252), l2.iloc[-63:].std() * math.sqrt(252)
        return min(1.5, TARGET / max(v21, v63)) - expo.iloc[-1]
    scen_tab = [dict(move=x, d_expo=scen(x)) for x in [-0.05, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03]]
    cuts = d.dropna(subset=["d_expo"]).nsmallest(15, "d_expo")
    cut_tab = [dict(date=i, ret=dret.get(i), rv21=x.rv21, d_expo=x.d_expo, expo=x.expo,
                    f5=fwd_ret(d.close, i, 5), f20=fwd_ret(d.close, i, 20)) for i, x in cuts.iterrows()]
    # “平静后突然大跌”：前一天仓位已满（≥100%）且当天跌超 3%
    calm = d[(d.expo.shift(1) >= 1.0) & (dret <= -0.03)]
    calm_tab = [dict(date=i, ret=dret.get(i), d_expo=x.d_expo, f5=fwd_ret(d.close, i, 5)) for i, x in calm.iterrows()]
    # CTA：多数趋势基金的共识——短期（约 1 个月）、中期（约 3 个月）、长期（约 1 年）三档趋势，
    # 每档同时看两种最常用的判断：现价比 N 天前高还是低（动量）、现价在均线上方还是下方（均线）
    d["cta"] = cta_signal(d.close)
    d["ma50"], d["ma200"] = d.close.rolling(50).mean(), d.close.rolling(200).mean()
    closes = d.close.values
    fut_dates = pd.bdate_range(ASOF + pd.Timedelta(days=1), periods=15)
    fut = []
    for k, fd in enumerate(fut_dates, start=1):
        row = dict(k=k, date=str(fd.date()))
        for _, _, n, _ in HZ:
            idx = len(closes) - 1 + k - n
            row[f"h{n}"] = closes[idx] if 0 <= idx < len(closes) else None
        fut.append(row)
    last = d.iloc[-1]
    C0 = last.close
    levels, hz_tab = [], []
    for nm, span, n, m in HZ:
        mom = float(closes[-1 - n]); ma = float(d.close.rolling(m).mean().iloc[-1])
        lo, hi = min(mom, ma), max(mom, ma)
        state = "看多" if C0 > hi else "看空" if C0 < lo else "中性"
        hz_tab.append(dict(hz=nm, span=span, mom=mom, ma=ma, m=m, lo=lo, hi=hi, state=state))
        levels.append(dict(name=f"{nm}：{span}前收盘", level=mom, dist=C0 / mom - 1, state="多" if C0 > mom else "空", how=f"{n} 个交易日前的收盘价"))
        levels.append(dict(name=f"{nm}：{m} 日均线", level=ma, dist=C0 / ma - 1, state="多" if C0 > ma else "空", how=f"最近 {m} 天收盘价平均"))
    above = d.close > d.ma200
    brk = d[(~above) & (above.shift(1).rolling(20).min() == 1)]
    brk = brk[brk.index >= "2000-01-01"]

    def mdd(day, n=20):
        i = d.index.get_loc(day); seg = d.close.iloc[i:i + n + 1]
        return seg.min() / d.close.iloc[i] - 1
    brk_tab = [dict(date=i, close=x.close, ma200=x.ma200, f5=fwd_ret(d.close, i, 5), f20=fwd_ret(d.close, i, 20),
                    dd20=mdd(i)) for i, x in brk.iterrows()]
    brk_df = pd.DataFrame(brk_tab)
    # 杠杆 ETF
    lev = pd.read_csv(os.path.join(HF, "hf_lev_etf_daily.csv"), parse_dates=["date"])
    piv = lev.pivot_table(index="date", columns="ticker", values="aum")
    L = lev.groupby("ticker")["leverage"].first()
    fac = (piv.shift(1) * L * (L - 1)).sum(axis=1, min_count=1)
    rr = ret.reindex(fac.index)
    hm = pd.read_csv(os.path.join(HF, "hf_market_daily.csv"), index_col="date", parse_dates=True)
    levdf = pd.DataFrame(dict(reb=fac * rr, ret=rr, vol=hm["cons_dollar_vol"].reindex(fac.index))).dropna(subset=["reb"])
    levdf["share"] = levdf.reb / levdf.vol
    per1 = float((piv.ffill().iloc[-1] * L * (L - 1)).sum()) * 0.01
    aum_tab = [dict(t=t, L=int(L[t]), aum=yi(piv[t].dropna().iloc[-1]),
                    per1=yi(piv[t].dropna().iloc[-1] * L[t] * (L[t] - 1) * 0.01)) for t in piv.columns if piv[t].notna().any()]
    lp = os.path.join(FL, "lev_etf_latest.csv")
    if os.path.exists(lp):  # 每天更新的最新规模优先
        ll = pd.read_csv(lp)
        per1 = float((ll.aum * ll.leverage * (ll.leverage - 1)).sum()) * 0.01
        aum_tab = [dict(t=x.ticker, L=int(x.leverage), aum=x.aum / 1e8, per1=x.aum * x.leverage * (x.leverage - 1) * 0.01 / 1e8, date=x.date) for x in ll.itertuples()]
    lev_top = levdf.reindex(levdf.reb.abs().sort_values(ascending=False).index).head(15)
    lev_tab = [dict(date=i, ret=x.ret, reb=yi(x.reb), share=x.share) for i, x in lev_top.iterrows()]
    # 期权 / Gamma
    oh = pd.read_csv(os.path.join(FL, "qqq_options_history.csv"))
    prof = pd.read_csv(os.path.join(FL, "qqq_gex_latest.csv"))
    curve = pd.read_csv(os.path.join(FL, "qqq_gex_curve.csv"))
    o = oh.iloc[-1]
    ratio = last.close / o.spot  # QQQ → 纳指点位换算
    c3 = d[d.index >= ASOF - pd.DateOffset(years=3)]
    chart = dict(dates=[str(i.date()) for i in c3.index], ohlc=c3[["open", "close", "low", "high"]].round(1).values.tolist(),
                 ma200=c3.ma200.round(1).tolist(), ma50=c3.ma50.round(1).tolist(), expo=c3.expo.round(3).tolist(),
                 rv=c3.rv21.round(3).tolist(), cta=c3.cta.round(2).tolist())
    l3 = levdf[levdf.index >= ASOF - pd.DateOffset(years=3)]
    levc = dict(dates=[str(i.date()) for i in l3.index], reb=(l3.reb / 1e8).round(1).tolist(), ret=l3.ret.round(4).tolist())
    n_long = sum(1 for x in hz_tab if x["state"] == "看多")
    cta_state = "偏多" if last.cta > 0.3 else "偏空" if last.cta < -0.3 else "多空各半"
    below = [x for x in levels if x["dist"] > 0]
    near = min(below, key=lambda x: x["dist"]) if below else min(levels, key=lambda x: abs(x["dist"]))
    # 结论：量化与做市商主要放大波动 → 列出各自会放大波动的点位
    C = last.close
    lead = "量化与做市商对市场的主要作用在于放大波动。"
    concl = []
    if not pd.isna(o.zero_gamma):
        zg = o.zero_gamma * ratio
        if C < zg:
            concl.append(f"做市商 Gamma 分界点：纳指 {zg:,.0f}（现价低 {1 - C/zg:.1%}）。现价在它下方，做市商跌时跟着卖、涨时跟着买，放大波动；站回 {zg:,.0f} 以上才会转为压低波动。")
        else:
            concl.append(f"做市商 Gamma 分界点：纳指 {zg:,.0f}（距现价 {zg/C - 1:+.1%}）。现在在它上方，做市商低买高卖、压低波动；跌破 {zg:,.0f} 后会转为跟着卖，放大下跌。")
        cw = o.call_wall * ratio
        if cw > C:
            concl[-1] += (f"上方阻力：纳指 {cw:,.0f} 附近（距现价 {cw/C - 1:+.1%}）。原因很简单：这个价位上，投资者卖给做市商的认购期权（看涨的权利）最多。"
                          f"指数涨到这附近时，做市商手里这批期权越来越值钱，为了不赌方向，他们得一边涨一边卖股票，卖盘最集中，所以不容易涨过去。")
    concl.append("CTA（多数趋势基金的共识）：看短期（1 个月）、中期（3 个月）、长期（1 年）三档趋势，每档同时看“现价比那时高还是低”和“现价在均线上方还是下方”。")
    downs, ups = [], []
    for x in hz_tab:
        if x["state"] == "看多":
            downs.append((x["hi"], f"{x['hz']} {x['hi']:,.0f}（转中性）")); downs.append((x["lo"], f"{x['hz']} {x['lo']:,.0f}（转空）"))
        elif x["state"] == "中性":
            downs.append((x["lo"], f"{x['hz']} {x['lo']:,.0f}（转空）")); ups.append((x["hi"], f"{x['hz']} {x['hi']:,.0f}（转多）"))
        else:
            ups.append((x["lo"], f"{x['hz']} {x['lo']:,.0f}（转中性）")); ups.append((x["hi"], f"{x['hz']} {x['hi']:,.0f}（转多）"))
    downs.sort(key=lambda t: -t[0]); ups.sort(key=lambda t: t[0])
    if downs:
        concl.append("CTA 下方止损线：" + "；".join(f"{t[1]}，距现价 {t[0]/C - 1:+.1%}" for t in downs) + "。跌破的档数越多，趋势基金卖得越多。")
    else:
        concl.append("CTA 下方止损线：三档都已看空，趋势基金基本已经卖完，继续下跌时的卖压来自空头加仓。")
    if ups:
        concl.append("CTA 上方翻多线：" + "；".join(f"{t[1]}，距现价 {t[0]/C - 1:+.1%}" for t in ups[:3]) + "。涨过后趋势基金开始买回，放大反弹。")
    # 杠杆 ETF：调仓占当天纳指成分股成交 ≥2% 才算明显（2019 年以来的经验）
    lv19 = levdf[levdf.index >= "2019-01-01"].copy()
    lv19["nx"] = ret.shift(-1).reindex(lv19.index)
    big = lv19[lv19.share.abs() >= 0.02]
    every = len(lv19) / max(len(big), 1)
    rev = float((big.nx * np.sign(big.ret)).mean()) if len(big) else float("nan")
    vol7 = float(hm["cons_dollar_vol"].dropna().tail(7).mean())
    mth = 0.02 * vol7 / per1 / 100  # 纳指要涨跌多少（小数）
    lev_aum = float(sum(x["aum"] for x in aum_tab)) if aum_tab else float("nan")
    concl.append(f"杠杆 ETF：3 倍做多、做空纳指的基金，每天收盘前都要把杠杆调回原来的倍数：纳指跌了要卖、涨了要买，而且都挤在收盘前最后十几分钟。"
                 f"按现在约 {lev_aum:,.0f} 亿美元的规模，纳指每涨跌 1%，收盘前要同向买卖约 {per1/1e8:.0f} 亿美元。"
                 f"<b>什么时候明显：</b>纳指单日跌到 {C*(1-mth):,.0f}（−{mth:.1%}）以下，或涨到 {C*(1+mth):,.0f}（+{mth:.1%}）以上时，调仓约 {0.02*vol7/1e8:.0f} 亿美元，"
                 f"超过当天成交的 2%，会比较明显。2019 年以来这种情况大约每 {every:.0f} 个交易日出现一次；节假日前后成交少，门槛会更低。"
                 f"<b>影响：</b>尾盘跟着同方向加速，收在当天最低或最高附近；第二天容易回吐一部分，历史平均约 {abs(rev):.1%}。")
    # 波动率控制：单日仓位变化 ≥5 个百分点算明显（2000 年以来约 7% 的交易日）
    base = lr.iloc[-62:].tolist()

    def expo_after(seq):
        x = pd.Series(base + seq)
        return min(1.5, TARGET / max(x.iloc[-21:].std() * math.sqrt(252), x.iloc[-63:].std() * math.sqrt(252)))
    e0 = float(expo.iloc[-1])
    dn = None
    for i in range(1, 301):
        mv = -i * 0.0005
        if e0 - expo_after([math.log(1 + mv)]) >= 0.05:
            dn = mv; break
    share_big = float((d.d_expo.abs()[d.index >= "2000-01-01"] >= 0.05).mean())
    # 之后每天只涨跌 1% 左右时，仓位怎么回升
    qd = pd.bdate_range(ASOF + pd.Timedelta(days=1), periods=80)
    seq, path = [], []
    for k in range(80):
        seq.append(math.log(1.01) if k % 2 == 0 else math.log(0.99)); path.append(expo_after(seq))
    j1 = next((k for k in range(80) if path[k] - e0 >= 0.10), None)
    j2 = next((k for k in range(80) if path[k] >= 0.8), None)
    bigdays = [i for i in lr.index[-21:] if abs(lr[i]) >= 0.04]
    bd = "、".join(f"{i.month}/{i.day}" for i in bigdays)
    if dn is not None:
        dn_txt = f"往下：明天要单日跌约 {abs(dn):.1%}（到 {C*(1+dn):,.0f}）仓位才会再降 5 个百分点，" + ("能卖的已经不多。" if e0 < 0.6 else "卖压会很集中。")
    else:
        dn_txt = "往下：明天单日再跌 15% 仓位也降不到 5 个百分点，能卖的已经不多。"
    up_txt = ""
    if j1 is not None:
        up_txt = (f"往上：如果之后每天只涨跌 1% 左右，约 {qd[j1]:%m/%d} 前后" + (f"（{bd} 的大波动移出一个月窗口）" if bd else "") +
                  f"仓位会升到约 {path[j1]:.0%}")
        up_txt += (f"；约 {qd[j2]:%m/%d} 前后回到约 {path[j2]:.0%}，变成持续的买盘。" if j2 is not None else "，变成持续的买盘。")
    concl.append(f"波动率控制：这类基金按“目标波动 ÷ 最近波动”定仓位，市场越颠簸仓位越低（最近一个月和三个月的波动取较大的那个）。"
                 f"现在近一个月波动 {last.rv21:.0%}，模型仓位 {e0:.0%}。"
                 f"<b>什么时候明显：</b>单日仓位变化超过 5 个百分点（2000 年以来约 {share_big:.0%} 的交易日）。{dn_txt}{up_txt}"
                 f"<b>影响：</b>市场平静了一段时间后突然大跌，它卖得最集中，会放大下跌；波动回落时则是缓慢、持续的买盘。")
    keys = dict(zg=(o.zero_gamma * ratio) if not pd.isna(o.zero_gamma) else None, cw=o.call_wall * ratio,
                down=downs[0][0] if downs else None, up=ups[0][0] if ups else None, lev_m=mth, close=C,
                downs=[t[0] for t in downs[:2]], ups=[t[0] for t in ups[:2]],
                vc_up=up_txt.replace('往上：', '', 1), vc_dn=dn, vc_e0=e0, vc_date=(str(qd[j1].date()) if j1 is not None else None), vc_back=(path[j1] if j1 is not None else None))
    out = dict(asof=ASOF, lead=lead, keys=keys, concl=concl, chart=chart, scen=scen_tab, cuts=cut_tab, target=TARGET, calm=calm_tab[-15:],
               calm_stat=dict(n=len(calm_tab), f5=float(np.nanmean([x["f5"] for x in calm_tab])) if calm_tab else None),
               now=dict(close=last.close, rv21=last.rv21, expo=last.expo, cta=last.cta, ma200=last.ma200, ma50=last.ma50, n_long=n_long),
               levels=levels, hz=hz_tab, future=fut, brk=brk_tab,
               brk_stat=dict(n=len(brk_df), f20=brk_df.f20.mean() if len(brk_df) else None,
                             dd20=brk_df.dd20.median() if len(brk_df) else None, win=(brk_df.f20 > 0).mean() if len(brk_df) else None),
               lev=dict(per1=yi(per1), aum=aum_tab, top=lev_tab, chart=levc,
                        share_med=float(levdf.share.abs().median()), p98=float(levdf.reb.abs().quantile(0.98)) / 1e8),
               gamma=dict(asof=o.date, spot=o.spot, ndx_ratio=ratio, total=yi(o.total_gex),
                          zero=None if pd.isna(o.zero_gamma) else o.zero_gamma, pc_oi=o.pc_oi, pc_vol=o.pc_vol,
                          call_wall=o.call_wall, put_wall=o.put_wall,
                          hist=oh.assign(total_gex=oh.total_gex / 1e8).where(oh.notna(), None).to_dict("records"),
                          prof=prof.assign(gex=prof.gex / 1e8).to_dict("records"),
                          curve=curve.assign(gex=curve.gex / 1e8).to_dict("records")))
    dump("quant", out)
    return out


# ---------------------------------------------------------------- 3 公司回购
def quarterize(f):
    """年初至今（YTD）的现金流 → 单季度。返回 {(start, end): 值}。"""
    f = f.copy(); f["start"] = pd.to_datetime(f["start"]); f["end"] = pd.to_datetime(f["end"])
    f = f.sort_values("filed").drop_duplicates(["start", "end"], keep="last")
    f["days"] = (f.end - f.start).dt.days
    q = {}
    for _, x in f[(f.days > 75) & (f.days < 105)].iterrows():
        q[(x.start, x.end)] = x.val
    for st, g in f.groupby("start"):
        g = g.sort_values("end")
        prev_end = prev_val = None
        for _, x in g.iterrows():
            if x.days < 75: continue
            if x.days < 105:
                prev_end, prev_val = x.end, x.val; continue
            if prev_end is not None and 75 < (x.end - prev_end).days < 105:
                q.setdefault((prev_end + pd.Timedelta(days=1), x.end), x.val - prev_val)
            prev_end, prev_val = x.end, x.val
    return q


def buyback():
    f = pd.read_csv(os.path.join(FL, "buyback_facts.csv"))
    mem = pd.read_csv(os.path.join(FL, "ndx_members.csv")).set_index("ticker")
    rows = []
    for t, g in f.groupby("ticker"):
        bb = g[g.concept == "PaymentsForRepurchaseOfCommonStock"]
        alt = g[g.concept == "PaymentsForRepurchaseOfEquity"]
        if len(alt) and (not len(bb) or pd.to_datetime(alt.end).max() > pd.to_datetime(bb.end).max() + pd.Timedelta(days=200)):
            bb = alt
        for kind, src in (("bb", bb), ("ni", g[g.concept == "NetIncomeLoss"])):
            if not len(src): continue
            for (st, en), v in quarterize(src).items():
                mid = st + (en - st) / 2
                rows.append(dict(ticker=t, kind=kind, start=st, end=en, cq=f"{mid.year}Q{mid.quarter}", y=mid.year, qn=mid.quarter, val=v))
    q = pd.DataFrame(rows).sort_values("end").drop_duplicates(["ticker", "kind", "cq"], keep="last")
    bbq = q[q.kind == "bb"]
    tot = bbq.groupby("cq").agg(val=("val", "sum"), n=("ticker", "nunique"))
    tot = tot[tot.index >= "2012Q1"]
    recent_n = tot.n.iloc[-8:].max()
    last_cq = tot[tot.n >= recent_n * 0.85].index[-1]
    tot = tot[tot.index <= last_cq]
    tt = tot.copy(); tt["y"] = tt.index.str[:4].astype(int); tt["qn"] = tt.index.str[-1].astype(int)
    cnt = tt.groupby("y").qn.count(); full_years = list(cnt[cnt == 4].index)
    sh = tt[tt.y.isin(full_years)].copy(); sh["share"] = sh.val / sh.groupby("y").val.transform("sum")
    season = sh.groupby("qn").share.agg(["mean", "min", "max"]).reset_index()
    p = q.pivot_table(index=["ticker", "y"], columns=["kind", "qn"], values="val")
    test = []
    for (t, y), x in p.iterrows():
        try:
            pv = p.loc[(t, y - 1)]
            ni3, ni3p, b4, b4p = x[("ni", 3)], pv[("ni", 3)], x[("bb", 4)], pv[("bb", 4)]
        except KeyError:
            continue
        if any(pd.isna(v) for v in (ni3, ni3p, b4, b4p)) or ni3p <= 0 or b4p <= 0: continue
        test.append(dict(t=t, y=y, ni_g=ni3 / ni3p - 1, bb_g=b4 / b4p - 1))
    test = pd.DataFrame(test)
    good, weak = test[test.ni_g > 0.15], test[test.ni_g <= 0.15]
    rank_corr = float(test.ni_g.rank().corr(test.bb_g.rank())) if len(test) > 10 else None
    by_year = [dict(y=int(y), n=len(x), ni=x.ni_g.median(), bb=x.bb_g.median()) for y, x in test.groupby("y")]
    ann = tt.groupby("y").val.sum()
    y_now, qn_now = int(last_cq[:4]), int(last_cq[-1])
    ytd = tt[tt.y == y_now].val.sum(); ytd_prev = tt[(tt.y == y_now - 1) & (tt.qn <= qn_now)].val.sum()
    # 静默期日历：季末前 14 天 → 财报发布后 1 天
    er = pd.read_csv(os.path.join(FL, "earnings_dates.csv"), parse_dates=["filed", "report_date"])
    w = bbq[bbq.end >= bbq.end.max() - pd.Timedelta(days=400)].groupby("ticker").val.sum().clip(lower=0)
    days = pd.bdate_range("2015-01-01", ASOF + pd.Timedelta(days=100))
    open_w = pd.Series(0.0, index=days); tot_w = 0.0
    yr = pd.Timedelta(days=364)
    for t, g in er.groupby("ticker"):
        wt = float(w.get(t, 0))
        if wt <= 0: continue
        ends = sorted(set(g[g.kind.isin(["10-Q", "10-K"])].report_date.dropna()))
        earn = sorted(set(g[g.kind == "earnings"].filed))
        if len(ends) < 4 or len(earn) < 4: continue
        ends_f = sorted(set(ends + [e + yr for e in ends if e > ASOF - yr]))
        earn_f = sorted(set(earn + [e + yr for e in earn if e > ASOF - yr and e + yr > max(earn) + pd.Timedelta(days=30)]))
        blk = np.zeros(len(days), dtype=bool)
        for e in ends_f:
            after = [x for x in earn_f if e < x <= e + pd.Timedelta(days=75)]
            stop = after[0] + pd.Timedelta(days=1) if after else e + pd.Timedelta(days=35)
            blk |= (days >= e - pd.Timedelta(days=14)) & (days <= stop)
        open_w += (~blk).astype(float) * wt; tot_w += wt
    share = open_w / tot_w
    dd = pd.DataFrame(dict(share=share, ret=ret.reindex(share.index))).dropna()
    hi, lo = dd[dd.share >= 0.7], dd[dd.share <= 0.3]
    perf = [dict(g="开窗公司 ≥70%（回购买盘足）", n=len(hi), avg=hi.ret.mean() * 252, vol=hi.ret.std() * math.sqrt(252), up=(hi.ret > 0).mean()),
            dict(g="开窗公司 ≤30%（多数在静默期）", n=len(lo), avg=lo.ret.mean() * 252, vol=lo.ret.std() * math.sqrt(252), up=(lo.ret > 0).mean())]
    mo = dd.groupby(dd.index.month).share.mean()
    cur_share = float(share[share.index <= ASOF].iloc[-1])
    fut = share[share.index > ASOF]
    nxt_blk = fut[fut < 0.5].index[0] if (fut < 0.5).any() else None
    after = fut[(fut.index > nxt_blk) & (fut >= 0.5)] if nxt_blk is not None else pd.Series(dtype=float)
    nxt_open = after.index[0] if len(after) else None
    qs = sorted(tot.index)[-8:]
    comp = []
    for t, g in bbq.groupby("ticker"):
        s = g.set_index("cq").val
        l4 = s[s.index.isin(qs[-4:])].sum(); p4 = s[s.index.isin(qs[:4])].sum()
        if l4 <= 0 and p4 <= 0: continue
        comp.append(dict(t=t, last=yi(s.get(qs[-1])), l4=yi(l4), p4=yi(p4), g=(l4 / p4 - 1) if p4 > 0 else None,
                         wt=float(mem.weight.get(t, np.nan))))
    comp = sorted(comp, key=lambda x: -(x["l4"] or 0))
    top5 = sum(x["l4"] for x in comp[:5]) / sum(x["l4"] for x in comp)
    q4s = float(season[season.qn == 4]["mean"].iloc[0])
    # 同比变化最大的公司（前 3 季合计，今年 vs 去年）
    cy = bbq[bbq.y == y_now]; cy = cy[cy.qn <= qn_now].groupby("ticker").val.sum()
    py = bbq[(bbq.y == y_now - 1) & (bbq.qn <= qn_now)].groupby("ticker").val.sum()
    delta = cy.reindex(py.index.union(cy.index)).fillna(0) - py.reindex(py.index.union(cy.index)).fillna(0)
    movers = dict(down=[dict(t=t, d=v / 1e8, now=cy.get(t, 0) / 1e8, prev=py.get(t, 0) / 1e8) for t, v in delta.nsmallest(5).items()],
                  up=[dict(t=t, d=v / 1e8, now=cy.get(t, 0) / 1e8, prev=py.get(t, 0) / 1e8) for t, v in delta.nlargest(5).items()])
    # 最近一次已经结束的静默期（多数回购额处于静默期的连续区间）
    past = share[share.index <= ASOF]
    low = past < 0.5
    last_blk = None
    if low.any():
        e_ = low[low].index[-1]
        seg = low[:e_]
        s_ = seg[~seg].index[-1] if (~seg).any() else seg.index[0]
        s_ = past.index[past.index.get_loc(s_) + 1] if s_ in past.index and not low[s_] else s_
        o_ = past.index[past.index.get_loc(e_) + 1] if past.index.get_loc(e_) + 1 < len(past) else None
        last_blk = (s_, e_, o_)
    hi_p, lo_p = perf[0], perf[1]
    st = "开窗期" if cur_share >= 0.5 else "静默期"
    win_txt = f"现在 {cur_share:.0%} 的回购额处于开窗期。"
    if nxt_blk is not None:
        win_txt += f"下一次静默期：约 {nxt_blk:%m/%d} 起多数公司暂停或减少回购"
        win_txt += (f"，到 {nxt_open:%m/%d} 前后财报陆续公布后重新开窗。" if nxt_open is not None else "。")
    if last_blk:
        win_txt += f"上一次静默期是 {last_blk[0]:%m/%d} 到 {last_blk[1]:%m/%d}" + (f"，{last_blk[2]:%m/%d} 起开窗。" if last_blk[2] is not None else "。")
    concl = [
        f"纳指成分股 {y_now-1} 年回购 {ann.get(y_now-1, np.nan)/1e8:,.0f} 亿美元；{y_now} 年前 {qn_now} 季 {ytd/1e8:,.0f} 亿，比去年同期 {(ytd/ytd_prev-1):+.0%}"
        + (f"，主要是{'、'.join(x['t'] for x in movers['down'][:2])}少买了。" if ytd < ytd_prev else "。"),
        f"开窗期和静默期的差别：2015 年以来，七成以上回购额处在开窗期的日子，纳指年化 {hi_p['avg']:+.0%}、年化波动 {hi_p['vol']:.0%}；"
        f"七成以上处在静默期的日子，年化 {lo_p['avg']:+.0%}、波动 {lo_p['vol']:.0%}。开窗期涨得更多、更稳"
        + ("，和“回购托底”一致；但差别也有财报季本身的影响。" if hi_p["avg"] > lo_p["avg"] else "；差别不明显。"),
        win_txt,
    ]
    s_chart = share[share.index >= ASOF - pd.DateOffset(years=2)]
    out = dict(asof=ASOF, concl=[c for c in concl if c],
               quarters=[dict(q=i, val=yi(x.val), n=int(x.n)) for i, x in tot.iterrows()],
               season=season.to_dict("records"),
               annual=[dict(y=int(k2), val=yi(v), full=int(k2) in full_years) for k2, v in ann.items()],
               ytd=dict(y=y_now, q=qn_now, now=yi(ytd), prev=yi(ytd_prev)), last_cq=last_cq,
               test=dict(n=len(test), good_n=len(good), weak_n=len(weak), good=good.bb_g.median() if len(good) else None,
                         weak=weak.bb_g.median() if len(weak) else None, good_up=(good.bb_g > 0).mean() if len(good) else None,
                         weak_up=(weak.bb_g > 0).mean() if len(weak) else None, rank_corr=rank_corr, by_year=by_year),
               window=dict(now=cur_share, next_blk=str(nxt_blk.date()) if nxt_blk is not None else None,
                           next_open=str(nxt_open.date()) if nxt_open is not None else None,
                           dates=[str(i.date()) for i in s_chart.index], share=s_chart.round(3).tolist(),
                           ndx=[None if pd.isna(v) else round(v, 0) for v in ndx.reindex(s_chart.index)],
                           perf=perf, month=[dict(m=int(k2), share=v) for k2, v in mo.items()]),
               companies=comp, n_companies=int(bbq.ticker.nunique()), movers=movers,
               last_blk=[str(x.date()) if x is not None else None for x in last_blk] if last_blk else None)
    dump("buyback", out)
    return out


# ---------------------------------------------------------------- 4 主动基金
def fms():
    fp = os.path.join(FL, "fms_manual.csv")
    m = pd.read_csv(fp) if os.path.exists(fp) else pd.DataFrame(columns=["month", "cash_pct", "tech_net_ow"])
    m = m.sort_values("month").reset_index(drop=True)
    mo = pd.DataFrame(dict(open=mk["open"].resample("ME").first(), close=ndx.resample("ME").last(),
                           low=mk["low"].resample("ME").min(), high=mk["high"].resample("ME").max()))
    mo.index = mo.index.strftime("%Y-%m")
    f1 = mo.close.shift(-1) / mo.close - 1; f3 = mo.close.shift(-3) / mo.close - 1
    f1[mo.index[-1]] = np.nan
    m["f1"] = m.month.map(f1); m["f3"] = m.month.map(f3)

    def grp(col, cuts, labels):
        x = m.dropna(subset=[col]); res = []
        for (a, b), lab in zip(cuts, labels):
            y = x[(x[col] > a) & (x[col] <= b)]
            y3 = y.dropna(subset=["f3"])
            res.append(dict(g=lab, n=len(y3), f1=y.f1.mean() if len(y) else None, f3=y3.f3.mean() if len(y3) else None,
                            up3=(y3.f3 > 0).mean() if len(y3) else None))
        return res
    cash_g = grp("cash_pct", [(-1, 4.0), (4.0, 5.0), (5.0, 99)], ["现金 ≤4%（仓位偏满）", "现金 4%~5%", "现金 >5%（比较谨慎）"])
    tech_g = grp("tech_net_ow", [(20, 999), (0, 20), (-999, 0)], ["科技超配 >20%", "科技超配 0~20%", "科技低配（负数）"])
    first = m.month.iloc[0] if len(m) else "2018-01"
    k = mo[mo.index >= first]
    mi = m.set_index("month")
    chart = dict(months=list(k.index), ohlc=k[["open", "close", "low", "high"]].round(0).values.tolist(),
                 cash=[mi.cash_pct.get(x) if len(m) else None for x in k.index],
                 tech=[mi.tech_net_ow.get(x) if len(m) else None for x in k.index])
    cf = pd.read_csv(os.path.join(HF, "hf_cftc.csv"), parse_dates=["report_date"])
    cf = cf[cf.report_date >= "2015-01-01"]
    am = cf.am_net_pct_oi * 100
    cft = dict(dates=[str(x.date()) for x in cf.report_date], am=am.round(1).tolist(),
               ndx=ndx.reindex(cf.report_date, method="ffill").round(0).tolist(), now=float(am.iloc[-1]),
               pct=float((am <= am.iloc[-1]).mean()))
    # 期货机构仓位的自动解读：看最近一轮下跌期间资产管理人有没有减仓，以及现在仓位的高低
    amS = pd.Series(am.values, index=cf.report_date.values)
    t_last = amS.index[-1]
    win = ndx[(ndx.index > t_last - pd.Timedelta(weeks=8)) & (ndx.index <= t_last)]
    peak_d = win.idxmax(); dd = float(win.iloc[-1] / win.max() - 1)
    a0 = float(amS[amS.index <= peak_d].iloc[-1]) if (amS.index <= peak_d).any() else float(amS.iloc[-5])
    a1 = float(amS.iloc[-1]); a4 = float(amS.iloc[-5]) if len(amS) > 5 else a0
    med = float(amS.median()); pct = float((amS <= a1).mean())
    reads = []
    if dd <= -0.05 and a1 - a0 >= -2:
        reads.append(("好的一面", f"长期资金没有恐慌离场：纳指从 {peak_d:%m/%d} 的高点跌了 {abs(dd):.0%}，同期资产管理人净多从 {a0:.0f}% 变成 {a1:.0f}%，"
                                  "下跌主要是量化资金和杠杆 ETF 的机械卖出，不是机构在撤。"))
    elif (dd <= -0.05 and a1 - a0 < -2) or a1 - a4 <= -3:
        base, frm = (a0, f"纳指从 {peak_d:%m/%d} 的高点跌了 {abs(dd):.0%}，同期") if dd <= -0.05 else (a4, "近 4 周")
        reads.append(("需要注意", f"机构在减仓：{frm}资产管理人净多从 {base:.0f}% 降到 {a1:.0f}%，期货上的长期资金也在撤，下跌可能不只是机械卖出。"))
    else:
        reads.append(("现在的状态", f"近 4 周资产管理人净多从 {a4:.0f}% 变为 {a1:.0f}%，变化不大，机构仓位比较稳定。"))
    if pct >= 0.7:
        reads.append(("风险的一面", f"仓位偏高（高于 2015 年以来 {pct:.0%} 的时间）。如果之后转向减仓，回到中位数 {med:.0f}% 还要减 {a1 - med:.0f} 个百分点，可以卖的空间不少。"))
    elif pct <= 0.3:
        reads.append(("另一面", f"仓位已经偏低（只高于 2015 年以来 {pct:.0%} 的时间），可以卖的空间不大，反而有回补买入的空间。"))
    else:
        reads.append(("另一面", f"仓位处在中间水平（高于 2015 年以来 {pct:.0%} 的时间），往哪个方向调都有空间。"))
    cft["reads"] = [dict(k=k, v=v) for k, v in reads]
    concl = []
    lc = m.dropna(subset=["cash_pct"]); lt = m.dropna(subset=["tech_net_ow"])
    if len(lc) and len(lt):
        lm = lc.iloc[-1]; lowq = float((lc.cash_pct <= lm.cash_pct).mean())
        t0 = lt.iloc[-1]; tprev = lt[lt.month < t0.month]
        dt = float(t0.tech_net_ow - tprev.tech_net_ow.iloc[-1]) if len(tprev) else 0.0
        tch = (f"科技超配已经明显降低（{t0.month} 净超配 {t0.tech_net_ow:.0f}%，上月 {tprev.tech_net_ow.iloc[-1]:.0f}%）" if dt <= -10 else
               f"科技超配明显上升（{t0.month} 净超配 {t0.tech_net_ow:.0f}%，上月 {tprev.tech_net_ow.iloc[-1]:.0f}%）" if dt >= 10 else
               f"科技净超配 {t0.tech_net_ow:.0f}%，变化不大")
        csh = f"现金 {lm.cash_pct:.1f}%（只有 {lowq:.0%} 的月份不高于它）"
        if lowq < 0.3:
            body = (f"，但{csh}仍然偏低。说明基金经理是把科技换成了别的股票，并没有把股票卖成现金，整体仓位还是偏满，还不算“卖光了”；一旦有坏消息，还有不少可以卖的。"
                    if dt <= -10 else f"，同时{csh}偏低，仓位偏满，风险偏高。")
        elif lowq > 0.7:
            body = (f"，而且{csh}偏高。说明大家真的在撤、接近“卖光了”，按历史反着看，反而容易在利好刺激下反弹。"
                    if dt <= -10 else f"，{csh}偏高，大家比较谨慎，按历史反着看偏正面。")
        else:
            body = f"，{csh}处在中间水平。"
        concl.append(tch + body)
        short_fms = (f"科技超配降到 {t0.tech_net_ow:.0f}%（上月 {tprev.tech_net_ow.iloc[-1]:.0f}%），" if dt <= -10 else f"科技净超配 {t0.tech_net_ow:.0f}%，") + \
                    (f"但现金只有 {lm.cash_pct:.1f}%，偏低：是换股不是撤离，仓位还偏满。" if lowq < 0.3 else
                     f"现金 {lm.cash_pct:.1f}%，偏高：大家在撤，反着看偏正面。" if lowq > 0.7 else f"现金 {lm.cash_pct:.1f}%，居中。")
        home_fms = tch
        if lowq < 0.3:
            home_fms += (f"，但现金 {lm.cash_pct:.1f}% 仍然偏低。说明基金经理是把科技换成了别的股票，并没有把股票卖成现金。" if dt <= -10 else
                         f"，现金 {lm.cash_pct:.1f}% 偏低，仓位偏满。") + "现金方面能够起到的支撑不强。"
        elif lowq > 0.7:
            home_fms += f"，现金 {lm.cash_pct:.1f}% 偏高，说明大家在撤。现金较多，之后买回的支撑较强。"
        else:
            home_fms += f"，现金 {lm.cash_pct:.1f}% 处在中间水平，现金方面的支撑一般。"
    if cash_g[0]["n"] and cash_g[2]["n"]:
        concl.append(f"历史上现金 ≤4% 时，之后 3 个月纳指平均 {cash_g[0]['f3']:+.1%}；现金 >5% 时平均 {cash_g[2]['f3']:+.1%}。")
    concl.append(f"每周更新的期货数据：资产管理人纳指期货净多占持仓 {cft['now']:.0f}%，高于 2015 年以来 {cft['pct']:.0%} 的时间。")
    rows = m.drop(columns=["f1", "f3"]).astype(object).where(m.drop(columns=["f1", "f3"]).notna(), None).to_dict("records")
    for rr_, (_, x) in zip(rows, m.iterrows()):
        rr_["f1"] = None if pd.isna(x.f1) else x.f1; rr_["f3"] = None if pd.isna(x.f3) else x.f3
    out = dict(asof=ASOF, concl=concl, short=locals().get("short_fms"), home=locals().get("home_fms"), rows=rows, cash_g=cash_g, tech_g=tech_g, chart=chart, cftc=cft,
               n=len(m), first=first, last=m.month.iloc[-1] if len(m) else None)
    dump("fms", out)
    return out


# ---------------------------------------------------------------- 主页
def third_fri(y, m):
    d = pd.Timestamp(y, m, 15)
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7)


def home(P, Q, B, F):
    cal = []
    qend = pd.Timestamp(P["current"]["qend"])
    td = pd.bdate_range(qend - pd.Timedelta(days=7), qend)
    c = P["current"]
    cal.append(dict(date=f"{td[-2]:%m/%d}–{td[-1]:%m/%d}", sort=str(td[-2].date()), what="季末养老金调仓", part="pension",
                    how=f"估算{'卖' if c['est'] > 0 else '买'}约 {abs(c['est']):.0f} 亿美元股票，纳指成分股约 {abs(c['est_ndx']):.0f} 亿，集中在尾盘"))
    if B["window"]["next_blk"]:
        nb = pd.Timestamp(B["window"]["next_blk"])
        cal.append(dict(date=f"{nb:%m/%d} 起", sort=str(nb.date()), what="多数公司进入回购静默期", part="buyback",
                        how="回购买盘减少" + (f"，约 {pd.Timestamp(B['window']['next_open']):%m/%d} 前后恢复" if B["window"]["next_open"] else "")))
    for i in range(2):
        mm = (ASOF.month - 1 + i) % 12 + 1; yy = ASOF.year + (ASOF.month - 1 + i) // 12
        tf = third_fri(yy, mm)
        if tf > ASOF:
            big = mm in (3, 6, 9, 12)
            cal.append(dict(date=f"{tf:%m/%d}", sort=str(tf.date()), part="quant",
                            what="期权到期" + ("（四巫日" + ("，纳指年度调仓生效）" if mm == 12 else "）") if big else ""),
                            how="期权集中到期，做市商的对冲仓位重置，当天成交放大"))
    below = [x for x in Q["levels"] if x["dist"] > 0]
    near = min(below, key=lambda x: x["dist"]) if below else Q["levels"][0]
    cal.append(dict(date="随时", sort="9999", what=f"CTA 止损线：{near['name']}", part="quant",
                    how=f"纳指 {near['level']:,.0f}（距现价 {near['dist']:+.1%}），跌破后趋势基金会减仓"))
    cal = sorted(cal, key=lambda x: x["sort"])
    pen_dir = -1 if c["est"] > 0 else 1
    vc, cta = Q["now"]["expo"], Q["now"]["cta"]
    q_dir = 1 if (cta > 0.3 and vc >= 0.8) else -1 if (cta < -0.3 or vc < 0.5) else 0
    b_dir = 1 if B["window"]["now"] >= 0.6 else -1 if B["window"]["now"] <= 0.3 else 0
    lc = [x for x in F["rows"] if x.get("cash_pct") is not None]
    f_dir = (-1 if lc[-1]["cash_pct"] <= 4.0 else 1 if lc[-1]["cash_pct"] >= 5.0 else 0) if lc else 0
    D = P["detail"]
    pen_txt = (f"本季到 {ASOF:%m/%d}，股票 {c['rs'] if 'rs' in c else D['rs']:+.1%}、债券 {D['rb']:+.1%}，季末估算要{'买' if c['est'] < 0 else '卖'}约 {abs(c['est']):.0f} 亿美元股票"
               f"（纳指成分股约 {abs(c['est_ndx']):.0f} 亿），约占季末两天纳指成分股成交的 {D['share2']:.1%}，{impact_word(D['share2'], c['est'] < 0)}。")
    K = Q["keys"]
    qk = []
    if K["zg"]: qk.append(f"做市商分界点 {K['zg']:,.0f}（在它下方放大波动）")
    if K["down"]: qk.append(f"CTA 下方止损线 {K['down']:,.0f}")
    if K["up"]: qk.append(f"CTA 上方翻多线 {K['up']:,.0f}")
    qk.append(f"杠杆 ETF 单日涨跌超过 {K['lev_m']:.1%} 才明显")
    q_txt = Q["lead"] + "关注点位：" + "；".join(qk) + "。"
    def pct(x): return f"{x:.0%}" if abs(x) >= 0.1 else f"{x:.1%}"
    N = D["need"]
    n3 = next((x for x in N if x.get("bmv") == 0.0 and x.get("th") == IMPACT_LO), {})
    zero = next((x for x in N if x.get("kind") == "zero"), {})
    tl = next((x for x in D["timeline"] if x["what"] == "最关键的半小时"), None)
    C = K["close"]
    up3 = next((x for x in N if x.get("kind") == "up3"), {})
    qe = pd.Timestamp(P["current"]["qend"])
    t = ""
    if n3.get("smv") is not None:
        t = f"股市要在现在基础上再跌约 {abs(n3['smv']):.0%}（纳指 {C*(1+n3['smv']):,.0f}），{qe.month} 月末的尾盘才会有明显的影响。"
    else:
        t = f"本季末养老金调仓{impact_word(D['share2'], c['est'] < 0)}。"
    if zero.get("smv") is not None:
        t += f"股市如果反弹约 {zero['smv']:.0%} 以上，养老金就不用调"
        t += (f"；反弹约 {up3['smv']:.0%} 以上会转为卖股票，季末尾盘承压。" if up3.get("smv") is not None else "。")
    pp = [t]
    qp = []
    if K["zg"]:
        qp.append(f"（1）做市商：纳指 {K['zg']:,.0f} 下方，放大波动；{K['zg']:,.0f} 以上压低波动。" + (f"上方阻力：纳指 {K['cw']:,.0f} 附近。" if K["cw"] > C else ""))
    if K["downs"] or K["ups"]:
        def lv(xs): return "，".join(f"{x:,.0f}" for x in xs)
        qp.append("（2）CTA：" + "；".join(([f"跌破放大{'两' if len(K['downs']) == 2 else '一'}个点位：{lv(K['downs'])}"] if K["downs"] else []) +
                                         ([f"涨超放大{'两' if len(K['ups']) == 2 else '一'}个点位：{lv(K['ups'])}"] if K["ups"] else [])) + "。")
    qp.append(f"（3）杠杆ETF：单日跌到 {C*(1-K['lev_m']):,.0f}（−{K['lev_m']:.1%}）以下，或涨到 {C*(1+K['lev_m']):,.0f}（+{K['lev_m']:.1%}）以上时，尾盘跟着同方向加速，收在当天最低或最高附近。")
    if K.get("vc_up"):
        qp.append(f"（4）波动率控制：{K['vc_up']}")
    elif K["vc_dn"] is not None:
        qp.append(f"（4）波动率控制：仓位 {K['vc_e0']:.0%}，单日再跌 {abs(K['vc_dn']):.0%}（{C*(1+K['vc_dn']):,.0f}）才会明显卖。")
    W = B["window"]; hp, lp = W["perf"][0], W["perf"][1]
    def md(x): x = pd.Timestamp(x); return f"{x.month}月{x.day}日"
    if W["now"] >= 0.5 and W["next_blk"]:
        bt = f"{md(W['next_blk'])}起，多数公司静默期" + (f"，{md(W['next_open'])}起再次开窗。" if W["next_open"] else "。")
    elif W["next_open"]:
        bt = f"现在多数公司在静默期，{md(W['next_open'])}起再次开窗。"
    else:
        bt = f"现在 {W['now']:.0%} 的回购额在开窗期。"
    bt += "开窗期涨得更多、更稳。" if hp["avg"] > lp["avg"] else "开窗期和静默期差别不大。"
    bp = [bt]
    fp = [F.get("home") or F.get("short") or F["concl"][0]]
    cards = [
        dict(part="pension", title="养老金再平衡", dir=pen_dir, text=pen_txt, points=pp,
             key=f"{abs(c['est']):.0f} 亿美元", key_l=f"本季末估算{'卖出' if c['est'] > 0 else '买入'}"),
        dict(part="quant", title="量化与做市商", dir=q_dir, text=q_txt, points=qp,
             key=f"{K['zg']:,.0f}" if K["zg"] else "—", key_l="做市商 Gamma 分界点（纳指）"),
        dict(part="buyback", title="公司回购", dir=b_dir, text=B["concl"][-1], points=bp,
             key=f"{B['window']['now']:.0%}", key_l="回购处于开窗期的比例"),
        dict(part="fms", title="主动基金配置", dir=f_dir, text=F["concl"][0], points=fp,
             key=(f"{lc[-1]['cash_pct']:.1f}%" if lc else "—"), key_l="基金经理现金比例"),
    ]
    start = ASOF - pd.DateOffset(years=1)
    dts = ndx[ndx.index >= start].index
    qc = Q["chart"]; qi = pd.to_datetime(qc["dates"])
    expo = pd.Series(qc["expo"], index=qi); ctas = pd.Series(qc["cta"], index=qi)
    lv = pd.Series(Q["lev"]["chart"]["reb"], index=pd.to_datetime(Q["lev"]["chart"]["dates"]))
    bw = pd.Series(B["window"]["share"], index=pd.to_datetime(B["window"]["dates"]))
    pen = {h["q"]: h["est"] for h in P["hist"]}
    pen_s = []
    for d0 in dts:
        qe = d0 + pd.offsets.QuarterEnd(0)
        lastd = ndx.index[(ndx.index <= qe)][-2:] if qe <= ASOF else []
        pen_s.append(-(pen.get(f"{qe.year}Q{qe.quarter}") or 0) / 2 if d0 in lastd else 0)
    fms_m = {x["month"]: x.get("cash_pct") for x in F["rows"]}
    combo = dict(dates=[str(x.date()) for x in dts], ndx=ndx.reindex(dts).round(0).tolist(),
                 pension=[round(v, 0) for v in pen_s], cta=ctas.reindex(dts).tolist(), expo=expo.reindex(dts).tolist(),
                 lev=lv.reindex(dts).fillna(0).tolist(), bb=bw.reindex(dts).tolist(),
                 cash=[fms_m.get(f"{x:%Y-%m}") for x in dts],
                 qend_next=dict(date=P["current"]["qend"], est=-c["est"]))
    dirs = [x["dir"] for x in cards]
    nb, ns = dirs.count(1), dirs.count(-1)
    summary = [
        f"四股力量现在：{nb} 股偏买、{ns} 股偏卖、{4-nb-ns} 股中性。",
        "养老金和杠杆 ETF 是按日历、按涨跌下的机械单，金额算得出来，主要影响季末或当天尾盘。",
        "最能放大行情的是量化资金：波动一升，波动率控制、CTA、杠杆 ETF、做市商一起卖；波动回落后又一起买回。",
        "回购和主动基金决定底子：回购开窗期有稳定买盘；基金经理现金越少，遇到坏消息越容易集中卖。",
    ]
    out = dict(asof=ASOF, cards=cards, calendar=cal, combo=combo, summary=summary, ndx=float(ndx.iloc[-1]), ndx_chg=float(ret.iloc[-1]))
    dump("home", out)


def sizes(P, Q, B, F):
    """四个分页“机制简介”里的体量，和美股市场对比（每天更新）。"""
    fp = os.path.join(RAW, "flows", "market_size.csv")
    ms = pd.read_csv(fp).iloc[-1] if os.path.exists(fp) else None
    us = float(ms.w5000) / 1000 if ms is not None else None      # 万亿美元（威尔希尔 5000 点位 ≈ 十亿美元）
    nc = float(ms.ndx_cap) / 1000 if ms is not None and ms.ndx_cap > 0 else None
    D = P["detail"]; vol = D["vol7"]                              # 纳指成分股一天成交，亿美元
    def wy(x): return f"{x:.1f} 万亿" if x >= 1 else f"{x * 10000:,.0f} 亿"
    mk = "对比：" + (f"美股总市值约 {us:.0f} 万亿美元，其中纳指 100 成分股约 {nc:.0f} 万亿；" if us and nc else "") + f"纳指成分股一天成交约 {vol:,.0f} 亿美元。"
    S, c = P["sizes"], P["current"]
    eq = S["equity"] + S["funds"]
    pen = [f"体量：美国养老金合计约 {S['total']:.1f} 万亿美元（{S['asof']}），其中股票（含股票基金）约 {eq:.1f} 万亿" +
           (f"，相当于美股总市值的 {eq / us:.0%}。" if us else "。") +
           f"但每个季度真正要调的只是“跑偏”的那一小部分：本季末估算{'买' if c['est'] < 0 else '卖'}约 {abs(c['est']):.0f} 亿，纳指成分股约 {abs(c['est_ndx']):.0f} 亿，约是纳指成分股一天成交的 {abs(c['est_ndx']) / vol:.1%}。", mk]
    lev = sum(x["aum"] for x in Q["lev"]["aum"]); g = Q["gamma"]
    qu = [f"体量：杠杆 ETF 约 {lev:,.0f} 亿美元（每天更新）；CTA 趋势基金约 3,000~4,000 亿、波动率控制基金约 3,000~5,000 亿（行业估算）；"
          f"做市商没有固定规模，看期权持仓：本站只算 QQQ 期权，现在纳指每涨跌 1%，做市商要{'同向' if g['total'] < 0 else '反向'}买卖约 {abs(g['total']):.0f} 亿。"
          + (f"前三类加起来约 {round((lev + 6000) / 500) * 500:,.0f}~{round((lev + 9000) / 500) * 500:,.0f} 亿，约占美股总市值的 {(lev + 7500) / 10000 / us:.0%}，但大跌时同一天、同一方向卖，所以影响远大于体量。" if us else ""), mk]
    an = [x for x in B["annual"] if x["full"]][-1]
    bb = [f"体量：纳指成分股 {an['y']} 年回购 {an['val']:,.0f} 亿美元" + (f"，约占纳指成分股市值的 {an['val'] / (nc * 10000):.1%}" if nc else "") +
          f"；平均每个交易日约 {an['val'] / 252:.0f} 亿，约是一天成交的 {an['val'] / 252 / vol:.1%}。量不大，但一年到头持续在买，开窗、静默的切换有固定时间。", mk]
    fm = ["体量：受访基金经理合计管理约 4,500~5,500 亿美元" + (f"，不到美股总市值的 1%。" if us else "。") +
          "它是一个样本，用来看全球主动基金经理整体的想法和仓位，而不是这些钱本身的买卖。", mk]
    out = dict(asof=ASOF, us=us, ndx=nc, vol=vol, pension=pen, quant=qu, buyback=bb, fms=fm)
    dump("size", out)
    return out

if __name__ == "__main__":
    P = pension(); print("养老金", *P["concl"], sep="\n  ")
    Q = quant(); print("量化", *Q["concl"], sep="\n  ")
    B = buyback(); print("回购", *B["concl"], sep="\n  ")
    F = fms(); print("主动", *F["concl"], sep="\n  ")
    home(P, Q, B, F); print("主页 ok")
    sizes(P, Q, B, F); print("体量 ok")
