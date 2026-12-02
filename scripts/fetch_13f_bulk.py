"""从 SEC 官网下载 13F 季度结构化数据包（zip）。
用法：python -I scripts/fetch_13f_bulk.py [起始年月 默认 2021-07]
数据页：https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets
包名两种：2023q1_form13f.zip（按日历季，装的是该季提交的申报）；
          01mar2024-31may2024_form13f.zip（按提交日期窗口）。
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, sec_get, sec_download

PAGE = "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets"
OUT = os.path.join(RAW, "13f")
MON = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}

def file_start_month(name):
    """返回数据包覆盖的提交起始年月 (y, m)，用于筛选。"""
    m = re.match(r"(\d{4})q(\d)_form13f", name)
    if m:
        return int(m.group(1)), (int(m.group(2)) - 1) * 3 + 1
    m = re.match(r"(\d{2})([a-z]{3})(\d{4})-", name)
    if m:
        return int(m.group(3)), MON[m.group(2)]
    raise ValueError(name)

def list_files():
    html = sec_get(PAGE).decode("utf-8", "ignore")
    links = re.findall(r'href="(/files/[^"]*form-13f-data-sets/([^"/]+\.zip))"', html)
    seen, out = set(), []
    for href, name in links:
        if name in seen:
            continue
        seen.add(name)
        out.append(("https://www.sec.gov" + href, name))
    return out

def main():
    start = sys.argv[1] if len(sys.argv) > 1 else "2021-07"
    sy, sm = int(start[:4]), int(start[5:7])
    files = [(u, n) for u, n in list_files() if file_start_month(n) >= (sy, sm)]
    files.sort(key=lambda x: file_start_month(x[1]))
    print(f"共 {len(files)} 个数据包（提交起始 ≥ {start}）")
    for url, name in files:
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"  已有 {name} {os.path.getsize(path)//2**20} MB")
            continue
        print(f"  下载 {name} ...", flush=True)
        sec_download(url, path)
        print(f"    完成 {os.path.getsize(path)//2**20} MB", flush=True)
    with open(os.path.join(OUT, "_files.txt"), "w", encoding="utf-8") as f:
        for url, name in files:
            f.write(f"{name}\t{url}\n")

if __name__ == "__main__":
    main()
