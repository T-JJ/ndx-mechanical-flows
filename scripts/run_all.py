"""一键刷新。用法（在 季节性换仓 目录下）：
    python -I scripts/run_all.py                # 全量：13F 包 → 过滤 → N-PORT → 行情 → 入库 → 分析 → 高频数据 → 建站
    python -I scripts/run_all.py --incremental  # 增量：只处理新出现的 13F 包；其余照常
    python -I scripts/run_all.py --hf-only      # 只更新高频数据（CFTC、杠杆 ETF、ICI、N-PORT 月度申赎）并重建网页
    python -I scripts/run_all.py --site-only    # 只重算分析和网页（数据不动）
    python -I scripts/run_all.py --flows-only   # 只更新“机械性资金”网站（docs/flows）的行情和期权，不抓 SEC
13F 季报截止：2/14、5/15、8/14、11/14；SEC 结构化数据包一般再晚 2–4 周才挂出。
高频部分失败不会中断 13F 部分（网页沿用上一版高频数据），失败原因见输出。
"""
import os, subprocess, sys
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = lambda n: os.path.join(BASE, "scripts", n)
mode = sys.argv[1] if len(sys.argv) > 1 else "--full"
HF = ["fetch_hf.py", "build_hf_db.py", "analyze_hf.py"]
FLOWS = ["fetch_flows.py", "analyze_flows.py"]  # “机械性资金”网站 docs/flows
SOFT = set(HF) | {"analyze_qa.py"} | set(FLOWS)  # 这些步骤失败只告警
if mode == "--site-only":
    steps = ["analyze.py", "analyze_hf.py", "analyze_qa.py", "build_site.py", "analyze_flows.py"]
elif mode == "--hf-only":
    steps = HF + ["analyze_qa.py", "build_site.py"] + FLOWS
elif mode == "--flows-only":
    steps = FLOWS
else:
    steps = ["fetch_13f_bulk.py", "fetch_nport.py", "build_universe.py", "fetch_market.py", "process_13f.py",
             "classify_managers.py", "build_db.py", "analyze.py"] + HF + ["analyze_qa.py", "build_site.py"] + FLOWS
env = dict(os.environ, PYTHONIOENCODING="utf-8")
failed = []
for s in steps:
    print(f"==> {s}", flush=True)
    args = ["--no-sec"] if (s == "fetch_flows.py" and mode == "--flows-only") else []
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", S(s)] + args, env=env, cwd=BASE)
    if r.returncode != 0:
        if s in SOFT:
            print(f"警告：{s} 失败（退出码 {r.returncode}），继续后续步骤", flush=True)
            failed.append(s)
            if s in HF and s != "analyze_hf.py":  # 抓取或建库失败时，后面的高频步骤也跳过
                steps_left = [x for x in HF if HF.index(x) > HF.index(s)]
                for x in steps_left:
                    if x in steps: steps.remove(x)
            continue
        sys.exit(f"{s} 失败，退出码 {r.returncode}")
print("全部完成" if not failed else f"完成，但这些高频步骤失败：{failed}")
