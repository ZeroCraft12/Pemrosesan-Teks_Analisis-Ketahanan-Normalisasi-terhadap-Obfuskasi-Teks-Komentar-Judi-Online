import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GOLD_PATH = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
RAW_POOL_PATH = PROJECT_ROOT / "outputs" / "swarm" / "x_raw_pool.jsonl"
OUT_CSV = PROJECT_ROOT / "outputs" / "swarm" / "x_candidates.csv"

COLUMNS = ["comment_id", "platform", "source_url", "raw_text", "suggested_bucket", "notes_hint"]


def load_gold_texts() -> Set[str]:
    texts: Set[str] = set()
    with GOLD_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t = row.get("raw_text", "")
            if t:
                texts.add(t)
    return texts


def has_unicode_font(s: str) -> bool:
    return any(
        0x1D400 <= ord(c) <= 0x1D7FF
        or 0x24B6 <= ord(c) <= 0x24EA
        or 0xFF00 <= ord(c) <= 0xFFEF
        or 0x0400 <= ord(c) <= 0x04FF
        or 0x0370 <= ord(c) <= 0x03FF
        for c in s
    )


def looks_indonesian(s: str) -> bool:
    id_words = re.compile(
        r"\b(yang|dan|di|ke|dari|ini|itu|untuk|dengan|pada|adalah|ada|tidak|gak|ga|nggak|yg|aja|bisa|akan|sudah|udah|jadi|kalau|kalo|karena|tapi|atau|juga|sama|kita|kami|mereka|saya|aku|gue|gw|lu|loe|kamu|anda|bosku|gacor|menang|kalah|main|hari|malam|pagi|siang|sore|baru|lagi|banget|bgt|parah|mantap|keren|persib|timnas|indonesia|jakarta|bandung|polri|judi|slot|togel|maxwin|depo|bonus|daftar|link|situs|resmi)\b",
        re.I,
    )
    return bool(id_words.search(s))


JUDOL_PROMO_RE = re.compile(
    r"(slot|gacor|maxwin|scatter|mahjong|olympus|pragmatic|habanero|pg\s*soft|freebet|freechip|bonus\s*(new\s*)?member|new\s*member|rungkat|parlay|mix\s*parlay|depo\b|deposit|withdraw|\bwd\b|wede\b|rtp\s*\d*|togel|toto|jackpot|\bjp\b|link\s*gacor|situs\s*(slot|judi|terpercaya)|daftar\s*resmi|pola\s*gacor)",
    re.I,
)
NON_JUDOL_SPAM_RE = re.compile(r"(pemersatu\s*bangsa|b0k3p|bokep|wts\s+acc|open\s+bo|vcs\b)", re.I)
ANTI_JUDOL_RE = re.compile(
    r"(stop\s*judol|korban\s*judol|bot\s*judol|judi\s*online|\bjudol\b|berantas\s*judi|anti\s*judi|kecanduan\s*judi|pemberantasan\s*judi|bandar\s*judi|mafia\s*judi)",
    re.I,
)
SLANG_RE = re.compile(r"\b(gacor|menang|hoki|max|cuan|dewa)\b", re.I)
ENTITY_NUM_RE = re.compile(
    r"\b(JKT48|AKB48|212|1933|1927|1945|U-23|U23|U-17|U17|Liga\s*1|Liga\s*2|Timnas\s*U\d+|A99|48\b|88\b|99\b)\b",
    re.I,
)


def main():
    gold_texts = load_gold_texts()
    raw_rows: List[Dict] = []
    seen_ids: Set[str] = set()
    seen_texts: Set[str] = set(gold_texts)

    with RAW_POOL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            txt = r["raw_text"]
            sid = r["status_id"]
            if sid in seen_ids or txt in seen_texts:
                continue
            # Strip @mentions and URLs to check actual content length
            cleaned_len = len(re.sub(r"(@\w+|https?://\S+)", "", txt).strip())
            if cleaned_len < 15:
                continue
            if not looks_indonesian(txt):
                continue
            if NON_JUDOL_SPAM_RE.search(txt):
                continue
            seen_ids.add(sid)
            seen_texts.add(txt)
            raw_rows.append(r)

    print(f"Filtered eligible Indonesian pool: {len(raw_rows)}", flush=True)

    buckets: Dict[str, List[Dict]] = {
        "judol_obfuscated": [],
        "judol_plain": [],
        "hard_negative_anti_judol": [],
        "hard_negative_slang": [],
        "hard_negative_entity_or_font": [],
        "normal": [],
    }

    for r in raw_rows:
        t = r["raw_text"]
        tag = r.get("source_tag", "")
        is_judol_src = tag.startswith("judol:")
        has_promo = bool(JUDOL_PROMO_RE.search(t))
        is_anti = bool(ANTI_JUDOL_RE.search(t))

        if is_anti and not (is_judol_src or re.search(r"(link\s*gacor|daftar\s*resmi|bonus\s*member|rtp\s*\d)", t, re.I)):
            r["_hint"] = "anti-judol news/criticism/education"
            buckets["hard_negative_anti_judol"].append(r)
        elif (is_judol_src and has_promo) or (has_promo and re.search(r"(link|daftar|depo|wd\b|wede|freebet|freechip|bonus|rtp|maxwin|scatter|mahjong|olympus|situs)", t, re.I)):
            # Check obfuscation
            is_obf = (
                has_unicode_font(t)
                or bool(re.search(r"[a-z][./_|][a-z][./_|][a-z]", t, re.I))
                or bool(re.search(r"\b[a-z]\s[a-z]\s[a-z]\b", t, re.I))
                or bool(re.search(r"[a-z][0-9][a-z]", t, re.I))
                or bool(re.search(r"\b(WD|WEDE|JP|JACKPOT)\b.*(BAYAR|LUNAS|CAIR|SALAM|TERBUKTI)", t, re.I))
                or bool(re.search(r"(TERBUKTI|LUNAS|CAIR).*\b(WD|WEDE|JP)\b", t, re.I))
            )
            if is_obf:
                r["_hint"] = "judol promo with Unicode font/leetspeak/fake WD-JP testimonial"
                buckets["judol_obfuscated"].append(r)
            else:
                r["_hint"] = "plain judol promo"
                buckets["judol_plain"].append(r)
        elif has_unicode_font(t) or ENTITY_NUM_RE.search(t):
            r["_hint"] = "legit entity with numbers or stylized Unicode font (non-judol)"
            buckets["hard_negative_entity_or_font"].append(r)
        elif SLANG_RE.search(t):
            r["_hint"] = "legit Indonesian slang (menang/gacor/hoki/max/cuan/dewa)"
            buckets["hard_negative_slang"].append(r)
        else:
            r["_hint"] = f"organic Indonesian post/reply ({tag})"
            buckets["normal"].append(r)

    for k, v in buckets.items():
        print(f"  available {k}: {len(v)}", flush=True)

    # Select balanced targets (aim ~140 rows total)
    targets = {
        "judol_obfuscated": 26,
        "judol_plain": 26,
        "hard_negative_anti_judol": 12,
        "hard_negative_slang": 15,
        "hard_negative_entity_or_font": 15,
        "normal": 48,
    }

    selected: List[Dict] = []
    for bname, limit in targets.items():
        cands = buckets[bname]
        # Diversify by username (max 4 per username for judol/normal)
        picked = []
        user_cnt: Counter = Counter()
        max_per_user = 4 if bname in ("judol_obfuscated", "judol_plain", "normal") else 8
        for r in cands:
            u = r["username"].lower()
            if user_cnt[u] < max_per_user:
                picked.append(r)
                user_cnt[u] += 1
                if len(picked) >= limit:
                    break
        # Top up if needed
        if len(picked) < limit:
            picked_ids = {x["status_id"] for x in picked}
            for r in cands:
                if r["status_id"] not in picked_ids:
                    picked.append(r)
                    if len(picked) >= limit:
                        break
        for r in picked:
            r["_bucket"] = bname
            selected.append(r)

    # Write CSV with utf-8-sig
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        for idx, r in enumerate(selected, start=1):
            writer.writerow(
                {
                    "comment_id": f"x_cand_{idx:04d}",
                    "platform": "X",
                    "source_url": r["source_url"],
                    "raw_text": r["raw_text"],
                    "suggested_bucket": r["_bucket"],
                    "notes_hint": r["_hint"],
                }
            )

    print(f"Wrote {len(selected)} rows to {OUT_CSV}", flush=True)
    final_counts = Counter(r["_bucket"] for r in selected)
    for k, v in final_counts.items():
        print(f"  selected {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
