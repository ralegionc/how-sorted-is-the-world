"""Download every GitTables 1M topic zip from Zenodo (record 6517052) into data/raw.

Skips files already present with the right size, so it can be re-run after an interruption.
"""
import json
import pathlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

RECORD = "https://zenodo.org/api/records/6517052"
RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    meta = json.load(urllib.request.urlopen(RECORD))
    files = sorted(meta["files"], key=lambda f: f["size"])
    (RAW / "manifest.json").write_text(json.dumps(
        [{"key": f["key"], "size": f["size"], "checksum": f["checksum"]} for f in files], indent=1))
    total = sum(f["size"] for f in files)
    todo = [f for f in files if not ((RAW / f["key"]).exists() and (RAW / f["key"]).stat().st_size == f["size"])]
    done = total - sum(f["size"] for f in todo)
    # Zenodo caps each connection near 0.85 MB/s, so fetch several at once, largest first.
    with ThreadPoolExecutor(8) as ex:
        for f in ex.map(fetch, sorted(todo, key=lambda f: -f["size"])):
            done += f["size"]
            print(f"{done / 1e9:6.2f}/{total / 1e9:.2f} GB  {f['key']}", flush=True)


def fetch(f):
    out = RAW / f["key"]
    url = f"https://zenodo.org/records/6517052/files/{f['key']}?download=1"
    tmp = out.with_suffix(".part")
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size != f["size"]:
                raise IOError(f"size mismatch {tmp.stat().st_size} != {f['size']}")
            tmp.replace(out)
            return f
        except Exception as e:  # retry on network trouble
            print(f"retry {f['key']}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    sys.exit(f"failed {f['key']}")


if __name__ == "__main__":
    main()
