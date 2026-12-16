import json
import sys
import time
from pathlib import Path
from typing import List, Set, Tuple

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_x import (
    RAW_POOL_PATH,
    extract_status_pairs,
    fetch_mirror_page,
    fetch_syndication_profile,
    flush_batch,
    load_gold_texts,
)

TARGET_HANDLES = [
    ("Kemkomdigi", "anti_judol", True),
    ("PPATK", "anti_judol", True),
    ("DivHumas_Polri", "anti_judol", False),
    ("partaisocmed", "anti_judol", True),
    ("msaid_didu", "anti_judol", False),
    ("officialJKT48", "entity_font", False),
    ("FaktaSepakbola", "slang", True),
    ("txtdarionlshop", "slang", True),
    ("idextratime", "slang", False),
    ("MPL_ID", "slang", False),
    ("onic_esports", "slang", False),
    ("persib_kultur", "slang", False),
    ("detikcom", "replies_judol", True),
    ("kompascom", "replies_judol", True),
]


def main():
    gold_texts = load_gold_texts()
    seen_ids: Set[str] = set()
    seen_texts: Set[str] = set(gold_texts)
    if RAW_POOL_PATH.exists():
        with RAW_POOL_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen_ids.add(rec["status_id"])
                    seen_texts.add(rec["raw_text"])
    print(f"Starting targeted pass. Existing pool: {len(seen_ids)}", flush=True)

    session = requests.Session()
    total_added = 0

    for handle, bucket_hint, crawl_replies in TARGET_HANDLES:
        pairs: List[Tuple[str, str]] = []
        html = fetch_mirror_page(handle, session)
        if html:
            pairs.extend(extract_status_pairs(html))
        # Also try syndication (gives up to 100 tweets)
        syn_pairs = fetch_syndication_profile(handle, session)
        if syn_pairs:
            pairs.extend(syn_pairs)

        # Deduplicate pairs preserving order
        seen_p = set()
        uniq_pairs = []
        for u, sid in pairs:
            if sid not in seen_p:
                seen_p.add(sid)
                uniq_pairs.append((u, sid))

        batch: List[Tuple[str, str, str]] = [(u, sid, f"target:{bucket_hint}:{handle}") for u, sid in uniq_pairs[:40]]

        if crawl_replies:
            for u, sid in uniq_pairs[:4]:
                t_html = fetch_mirror_page(f"{u}/status/{sid}", session)
                for ru, rsid in extract_status_pairs(t_html):
                    batch.append((ru, rsid, f"treply:{bucket_hint}:{handle}"))
                time.sleep(0.5)

        added = flush_batch(batch, seen_ids, seen_texts)
        total_added += added
        print(f"[{bucket_hint}] @{handle}: {len(uniq_pairs)} pairs, +{added} saved (total +{total_added})", flush=True)
        time.sleep(1.5)

    print(f"Targeted pass finished! Added {total_added} new tweets.", flush=True)


if __name__ == "__main__":
    main()
