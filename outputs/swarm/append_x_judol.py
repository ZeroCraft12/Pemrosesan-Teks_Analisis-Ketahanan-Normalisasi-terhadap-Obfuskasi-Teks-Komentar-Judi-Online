import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GOLD_PATH = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
RAW_POOL_PATH = PROJECT_ROOT / "outputs" / "swarm" / "x_raw_pool.jsonl"
CSV_PATH = PROJECT_ROOT / "outputs" / "swarm" / "x_candidates.csv"

COLUMNS = ["comment_id", "platform", "source_url", "raw_text", "suggested_bucket", "notes_hint"]

JUDOL_PROMO_RE = re.compile(
    r"(slot|gacor|maxwin|scatter|mahjong|olympus|pragmatic|habanero|pg\s*soft|freebet|freechip|bonus\s*(new\s*)?member|new\s*member|rungkat|parlay|mix\s*parlay|depo\b|deposit|withdraw|\bwd\b|wede\b|rtp\s*\d*|togel|toto|jackpot|\bjp\b|link\s*gacor|situs\s*(slot|judi|terpercaya)|daftar\s*resmi|pola\s*gacor|bandar|4d\b)",
    re.I,
)
NON_JUDOL_SPAM_RE = re.compile(r"(pemersatu\s*bangsa|b0k3p|bokep|wts\s+acc|open\s+bo|vcs\b)", re.I)


def has_unicode_font(s: str) -> bool:
    return any(
        0x1D400 <= ord(c) <= 0x1D7FF
        or 0x24B6 <= ord(c) <= 0x24EA
        or 0xFF00 <= ord(c) <= 0xFFEF
        or 0x0400 <= ord(c) <= 0x04FF
        or 0x0370 <= ord(c) <= 0x03FF
        for c in s
    )


def main():
    gold_texts: Set[str] = {
        r["raw_text"]
        for r in csv.DictReader(GOLD_PATH.open("r", encoding="utf-8-sig", newline=""))
        if r.get("raw_text")
    }
    existing_rows = list(csv.DictReader(CSV_PATH.open("r", encoding="utf-8-sig", newline="")))
    seen_urls: Set[str] = {r["source_url"] for r in existing_rows}
    seen_texts: Set[str] = gold_texts | {r["raw_text"] for r in existing_rows}
    existing_users = Counter(r["source_url"].split("/")[3].lower() for r in existing_rows if r["suggested_bucket"].startswith("judol"))

    cands_obf: List[Dict] = []
    cands_plain: List[Dict] = []

    with RAW_POOL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = r["raw_text"]
            url = r["source_url"]
            if url in seen_urls or txt in seen_texts:
                continue
            if not r.get("source_tag", "").startswith("judol:"):
                continue
            if NON_JUDOL_SPAM_RE.search(txt) or not JUDOL_PROMO_RE.search(txt):
                continue
            if len(re.sub(r"(@\w+|https?://\S+)", "", txt).strip()) < 15:
                continue

            is_obf = (
                has_unicode_font(txt)
                or bool(re.search(r"[a-z][./_|][a-z][./_|][a-z]", txt, re.I))
                or bool(re.search(r"\b[a-z]\s[a-z]\s[a-z]\b", txt, re.I))
                or bool(re.search(r"[a-z][0-9][a-z]", txt, re.I))
                or bool(re.search(r"\b(WD|WEDE|JP|JACKPOT)\b.*(BAYAR|LUNAS|CAIR|SALAM|TERBUKTI)", txt, re.I))
                or bool(re.search(r"(TERBUKTI|LUNAS|CAIR|LUBERR|CUAN).*\b(WD|WEDE|JP)\b", txt, re.I))
            )
            seen_urls.add(url)
            seen_texts.add(txt)
            if is_obf:
                r["_bucket"] = "judol_obfuscated"
                r["_hint"] = "diverse judol promo with Unicode font/leetspeak/separators/fake WD-JP"
                cands_obf.append(r)
            else:
                r["_bucket"] = "judol_plain"
                r["_hint"] = "diverse plain judol promo"
                cands_plain.append(r)

    print(f"New eligible diverse judol candidates: obf={len(cands_obf)}, plain={len(cands_plain)}", flush=True)

    # Sort so accounts with fewer existing rows come first (maximize brand diversity!)
    cands_obf.sort(key=lambda r: existing_users[r["username"].lower()])
    cands_plain.sort(key=lambda r: existing_users[r["username"].lower()])

    picked: List[Dict] = []
    added_per_user: Counter = Counter()

    def pick_from(pool: List[Dict], target: int):
        count = 0
        for r in pool:
            u = r["username"].lower()
            if added_per_user[u] >= 3:
                continue
            picked.append(r)
            added_per_user[u] += 1
            count += 1
            if count >= target:
                break

    pick_from(cands_obf, 14)
    pick_from(cands_plain, 24 - len(picked))

    start_idx = len(existing_rows) + 1
    for i, r in enumerate(picked):
        existing_rows.append(
            {
                "comment_id": f"x_cand_{start_idx + i:04d}",
                "platform": "X",
                "source_url": r["source_url"],
                "raw_text": r["raw_text"],
                "suggested_bucket": r["_bucket"],
                "notes_hint": r["_hint"],
            }
        )

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(existing_rows)

    print(f"Added {len(picked)} new diverse judol candidates. New total: {len(existing_rows)}", flush=True)
    print("New bucket counts:", dict(Counter(r["suggested_bucket"] for r in existing_rows)), flush=True)
    print("Added brands:", dict(added_per_user), flush=True)


if __name__ == "__main__":
    main()
