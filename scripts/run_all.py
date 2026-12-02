"""一键刷新。用法（在 季节性换仓 目录下）：
    python -I scripts/run_all.py                # 全量：下载缺失的 13F 包 → 过滤 → N-PORT → 行情 → 入库 → 分析 → 建站
    python -I scripts/run_all.py --incremental  # 增量：只处理新出现的 13F 包；行情、N-PORT、分析、建站照常
    python -I scripts/run_all.py --site-only    # 只重算分析和网页（数据不动）
13F 季报截止：2/14、5/15、8/14、11/14；SEC 结构化数据包一般再晚 2–4 周才挂出。
"""
import os, subprocess, sys
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = lambda n: os.path.join(BASE, "scripts", n)
mode = sys.argv[1] if len(sys.argv) > 1 else "--full"
if mode == "--site-only":
    steps = ["analyze.py", "build_site.py"]
else:
    steps = ["fetch_13f_bulk.py", "fetch_nport.py", "build_universe.py", "fetch_market.py", "process_13f.py",
             "classify_managers.py", "build_db.py", "analyze.py", "build_site.py"]
env = dict(os.environ, PYTHONIOENCODING="utf-8")
for s in steps:
    print(f"==> {s}", flush=True)
    r = subprocess.run([sys.executable, "-I", S(s)], env=env, cwd=BASE)
    if r.returncode != 0:
        sys.exit(f"{s} 失败，退出码 {r.returncode}")
print("全部完成")
