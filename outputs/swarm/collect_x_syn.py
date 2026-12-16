import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_x import RAW_POOL_PATH, flush_batch, load_gold_texts

gold_texts = load_gold_texts()
seen_ids = set()
seen_texts = set(gold_texts)
for line in open(RAW_POOL_PATH, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        seen_ids.add(r["status_id"])
        seen_texts.add(r["raw_text"])

handles = [
    "JayaKatwang15",
    "PartaiSocmed",
    "txtdarionlshop",
    "ngumbar_cuan",
    "BolaSportcom",
    "slotgacorr_",
]
kw = re.compile(r"(judol|judi online|stop judi|korban judi|berantas judi|gacor|cuan|hoki|menang|dewa\b)", re.I)

batch = []
for h in handles:
    try:
        r = requests.get(
            f"https://syndication.twitter.com/srv/timeline-profile/screen-name/{h}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        if r.status_code != 200:
            print(h, r.status_code, flush=True)
            time.sleep(2.5)
            continue
        m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', r.text)
        if not m:
            continue
        data = json.loads(m.group(1))
        entries = data.get("props", {}).get("pageProps", {}).get("timeline", {}).get("entries", [])
        matched = 0
        for e in entries:
            t = e.get("content", {}).get("tweet", {})
            txt = t.get("full_text") or t.get("text") or ""
            sid = t.get("id_str")
            if sid and txt and kw.search(txt):
                batch.append((h, sid, f"syn_kw:{h}"))
                matched += 1
        print(h, "entries:", len(entries), "matched:", matched, flush=True)
    except Exception as ex:
        print(h, ex, flush=True)
    time.sleep(2.5)

added = flush_batch(batch, seen_ids, seen_texts)
print("Added from syndication kw:", added, flush=True)
