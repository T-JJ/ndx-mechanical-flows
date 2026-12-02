"""生成静态网站到 docs/（GitHub Pages 从 main 分支 /docs 发布）。数据 JSON 由 analyze.py 写到 docs/data/。"""
import os, sys, shutil, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DOCS, BASE

def main():
    os.makedirs(os.path.join(DOCS, "data"), exist_ok=True)
    shutil.copy(os.path.join(BASE, "scripts", "site_template.html"), os.path.join(DOCS, "index.html"))
    open(os.path.join(DOCS, ".nojekyll"), "w").close()
    meta = json.load(open(os.path.join(DOCS, "data", "meta.json"), encoding="utf-8"))
    print("网站已生成 docs/index.html，最新报告期", meta["last_period"], "生成于", meta["generated"])

if __name__ == "__main__":
    main()
