"""公共工具：路径、SEC 请求头、限速下载。"""
import os, sys, time, json, urllib.request, urllib.error

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data", "raw")
PROC = os.path.join(BASE, "data", "processed")
DOCS = os.path.join(BASE, "docs")
# SEC 要求声明式 User-Agent（机构名 + 联系方式），这里用项目通用标识，不含个人信息
UA = "ndx-rotation-tracker admin@ndx-rotation.example"
HEADERS = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}

_last = [0.0]
def sec_get(url, retries=4, sleep=0.12, timeout=180):
    """SEC 限速 10 次/秒，这里固定 ≥0.12s 间隔；失败指数退避。返回 bytes。"""
    import gzip
    host = url.split("/")[2]
    hdr = dict(HEADERS, Host=host)
    for i in range(retries):
        dt = time.time() - _last[0]
        if dt < sleep:
            time.sleep(sleep - dt)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers=hdr)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            wait = 2 ** i
            print(f"  HTTP {e.code} {url} 重试 {wait}s", file=sys.stderr)
            time.sleep(wait)
        except Exception as e:  # noqa
            wait = 2 ** i
            print(f"  {type(e).__name__}: {e} 重试 {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"下载失败: {url}")

def sec_download(url, path, expected_size=None):
    """下载到文件；已存在且大小匹配则跳过。"""
    if os.path.exists(path):
        if expected_size is None or os.path.getsize(path) == expected_size:
            return False
    tmp = path + ".part"
    data = sec_get(url, timeout=600)
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return True

def quarter_end(d):
    """'2024-03-31' -> '2024Q1'"""
    y, m = int(d[:4]), int(d[5:7])
    return f"{y}Q{(m - 1) // 3 + 1}"
