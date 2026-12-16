import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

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

NEW_HANDLES = [
    "DensusTotoVIP",
    "Aslibandar89",
    "GTATOGEL",
    "hokislotgacor",
    "LiszaW23467",
    "slotgacorr_",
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

    session = requests.Session()
    total_added = 0
    for h in NEW_HANDLES:
        pairs = []
        html = fetch_mirror_page(h, session)
        if html:
            pairs.extend(extract_status_pairs(html))
        if not pairs:
            pairs.extend(fetch_syndication_profile(h, session))
        batch = [(u, sid, f"judol:{h}") for u, sid in pairs[:20]]
        added = flush_batch(batch, seen_ids, seen_texts)
        total_added += added
        print(f"[diverse_judol] @{h}: {len(pairs)} found, +{added} saved (total +{total_added})", flush=True)
        time.sleep(0.5)

    print(f"Done! Added {total_added} diverse judol tweets.", flush=True)


if __name__ == "__main__":
    main()
