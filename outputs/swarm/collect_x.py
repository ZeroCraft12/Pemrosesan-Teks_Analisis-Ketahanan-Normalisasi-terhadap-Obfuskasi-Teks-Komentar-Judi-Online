import csv
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GOLD_PATH = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
OUT_DIR = PROJECT_ROOT / "outputs" / "swarm"
RAW_POOL_PATH = OUT_DIR / "x_raw_pool.jsonl"

MIRRORS = [
    "https://www.teapaw.org",
    "https://xitter.cf",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

VIRAL_ACCOUNTS = [
    "detikcom",
    "kompascom",
    "CNNIndonesia",
    "tvOneNews",
    "TimnasIndonesia",
    "PSSI",
    "idextratime",
    "BolaSportcom",
    "MPL_ID",
    "RRQ_Team",
    "evosesports",
    "onic_esports",
    "IndoPopBase",
    "kegblgnunfaedh",
    "tanyarlfes",
    "convomf",
    "JKT48",
    "tempodotco",
    "TirtoID",
    "persib_kultur",
    "BobotohMalaysia",
    "kurawa",
    "JayaKatwang15",
]

JUDOL_ACCOUNTS = [
    "tmochies",
    "officialmesin",
    "rawontoto",
    "tobatnyelot",
    "slotgacorkd",
    "Dewa234official",
    "SLOTSCATTER99",
    "slotgacormania",
    "polamaxwin99",
    "slotmantap2024",
    "303situs",
    "Dewa234Resmi",
    "jaminmaxwin",
    "tuak_88",
    "bocoran_slot",
    "SLOTMAXWINJP",
    "jaguar33maxwin",
    "OfficialSlot633",
    "slot1402",
    "UserG_indonesia",
    "officialqq_slt",
    "id_rmpkr",
]

BAD_USERS = {"i", "intent", "share", "search", "explore", "home", "settings", "hashtag"}


def load_gold_texts() -> Set[str]:
    texts: Set[str] = set()
    if not GOLD_PATH.exists():
        return texts
    with GOLD_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = row.get("raw_text", "")
            if t:
                texts.add(t)
    return texts


def extract_status_pairs(html: str) -> List[Tuple[str, str]]:
    pairs = re.findall(r"/([A-Za-z0-9_]{1,20})/status/(\d{10,22})", html)
    out: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for user, sid in pairs:
        if user.lower() in BAD_USERS:
            continue
        if sid not in seen:
            seen.add(sid)
            out.append((user, sid))
    return out


def fetch_mirror_page(path: str, session: requests.Session) -> str:
    mirrors = MIRRORS[:]
    random.shuffle(mirrors)
    for base in mirrors:
        url = f"{base}/{path.lstrip('/')}"
        try:
            r = session.get(url, headers=HEADERS, timeout=7)
            if r.status_code == 200 and len(r.text) > 4000:
                return r.text
        except Exception:
            pass
    return ""


def fetch_syndication_profile(handle: str, session: requests.Session) -> List[Tuple[str, str]]:
    url = f"https://syndication.twitter.com/srv/timeline-profile/screen-name/{handle}"
    try:
        r = session.get(url, headers=HEADERS, timeout=7)
        if r.status_code == 200:
            ids = list(dict.fromkeys(re.findall(r'"id_str":"(\d{10,22})"', r.text)))
            if not ids:
                ids = list(dict.fromkeys(re.findall(r"/status/(\d{10,22})", r.text)))
            return [(handle, sid) for sid in ids]
    except Exception:
        pass
    return []


def fetch_fxtwitter(item: Tuple[str, str, str]) -> Optional[Dict]:
    user, sid, tag = item
    url = f"https://api.fxtwitter.com/{user}/status/{sid}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=7)
        if r.status_code == 200:
            data = r.json()
            tweet = data.get("tweet")
            if tweet and tweet.get("text"):
                return {
                    "status_id": str(tweet.get("id") or sid),
                    "username": tweet.get("author", {}).get("screen_name") or user,
                    "source_url": tweet.get("url") or f"https://x.com/{user}/status/{sid}",
                    "raw_text": tweet["text"],
                    "lang": tweet.get("lang", ""),
                    "replying_to": tweet.get("replying_to"),
                    "source_tag": tag,
                }
    except Exception:
        pass
    return None


def flush_batch(batch: List[Tuple[str, str, str]], seen_ids: Set[str], seen_texts: Set[str]) -> int:
    todo = []
    for u, sid, tag in batch:
        if sid not in seen_ids:
            seen_ids.add(sid)
            todo.append((u, sid, tag))
    if not todo:
        return 0
    added = 0
    with ThreadPoolExecutor(max_workers=8) as ex, RAW_POOL_PATH.open("a", encoding="utf-8") as out_f:
        futures = [ex.submit(fetch_fxtwitter, item) for item in todo]
        for fut in as_completed(futures):
            tweet = fut.result()
            if not tweet:
                continue
            txt = tweet["raw_text"].strip()
            if not txt or txt in seen_texts:
                continue
            seen_texts.add(txt)
            out_f.write(json.dumps(tweet, ensure_ascii=False) + "\n")
            added += 1
    return added


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold_texts = load_gold_texts()
    print(f"Loaded {len(gold_texts)} gold_standard raw_texts.", flush=True)

    seen_ids: Set[str] = set()
    seen_texts: Set[str] = set(gold_texts)
    if RAW_POOL_PATH.exists():
        with RAW_POOL_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen_ids.add(rec["status_id"])
                    seen_texts.add(rec["raw_text"])
    print(f"Existing pool size: {len(seen_ids)}", flush=True)

    session = requests.Session()
    total_added = 0

    for handle in VIRAL_ACCOUNTS:
        html = fetch_mirror_page(handle, session)
        pairs = extract_status_pairs(html)
        if not pairs:
            pairs = fetch_syndication_profile(handle, session)
        batch = [(u, sid, f"viral:{handle}") for u, sid in pairs[:10]]
        for u, sid in pairs[:2]:
            t_html = fetch_mirror_page(f"{u}/status/{sid}", session)
            for ru, rsid in extract_status_pairs(t_html):
                batch.append((ru, rsid, f"reply:{handle}"))
        added = flush_batch(batch, seen_ids, seen_texts)
        total_added += added
        print(f"[viral] @{handle}: {len(pairs)} found, +{added} saved (total +{total_added})", flush=True)
        time.sleep(0.5)

    for handle in JUDOL_ACCOUNTS:
        html = fetch_mirror_page(handle, session)
        pairs = extract_status_pairs(html)
        if not pairs:
            pairs = fetch_syndication_profile(handle, session)
        batch = [(u, sid, f"judol:{handle}") for u, sid in pairs[:15]]
        added = flush_batch(batch, seen_ids, seen_texts)
        total_added += added
        print(f"[judol] @{handle}: {len(pairs)} found, +{added} saved (total +{total_added})", flush=True)
        time.sleep(0.5)

    print(f"Finished! Total added: {total_added}", flush=True)


if __name__ == "__main__":
    main()
