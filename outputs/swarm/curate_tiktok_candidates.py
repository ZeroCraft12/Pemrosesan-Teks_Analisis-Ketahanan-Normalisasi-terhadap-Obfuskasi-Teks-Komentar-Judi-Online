import csv
import json
import re
import unicodedata
import requests

# 1. Quick check of 3 extra videos
extra_vids = [
    ("disai88", "7713747560481082644"),
    ("areagalauku", "7703140729006066962"),
    ("kai.sptraa", "7707240751150714119"),
]
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"}
extra_rows = []
for user, vid in extra_vids:
    u = f"https://www.tiktok.com/@{user}/video/{vid}"
    try:
        r = requests.get(f"https://www.tiktok.com/api/comment/list/?aid=1988&aweme_id={vid}&count=50&cursor=0", headers={**headers, "Referer": u}, timeout=10).json()
        for c in (r.get("comments") or []):
            if c.get("cid") and c.get("text"):
                extra_rows.append({"cid": str(c["cid"]), "source_url": u, "raw_text": c["text"]})
    except Exception:
        pass

# 2. Load pool + gold_standard_labeled.csv for anti-leakage
pool = [json.loads(l) for l in open(r"outputs\swarm\tiktok_raw_pool.jsonl", encoding="utf-8")] + extra_rows

gold_texts = set()
with open(r"data\processed\gold_standard_labeled.csv", "r", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r.get("raw_text"):
            gold_texts.add(r["raw_text"].strip())

# Deduplicate pool by exact raw_text and exclude gold_texts and non-Indonesian spam
seen_text = set()
clean_pool = []
for r in pool:
    t = r["raw_text"]
    ts = t.strip()
    if not ts or ts in seen_text or ts in gold_texts:
        continue
    if "iamajmontano" in r["source_url"] or "google" in r["source_url"] or "mighty.043" in r["source_url"] or "zavutian_xs" in r["source_url"]:
        continue
    seen_text.add(ts)
    clean_pool.append(r)

print(f"Clean unique pool: {len(clean_pool)}")

# 3. Classify into buckets carefully
HOMO = str.maketrans({
    "а":"a","А":"A","е":"e","Е":"E","о":"o","О":"O","р":"p","Р":"P","с":"c","С":"C",
    "у":"y","У":"Y","х":"x","Х":"X","і":"i","І":"I","ј":"j","к":"k","К":"K",
    "м":"m","М":"M","н":"h","Н":"H","т":"t","Т":"T","в":"b","В":"B",
    "α":"a","β":"b","ε":"e","ι":"i","κ":"k","ο":"o","ρ":"p","τ":"t","υ":"u","χ":"x",
})

def has_fancy_font(s):
    for ch in s:
        o = ord(ch)
        if (0x1D400 <= o <= 0x1D7FF) or (0xFF01 <= o <= 0xFF5E) or (0x24B6 <= o <= 0x24E9):
            return True
    return False

judol_obf_list = []
judol_plain_list = []
hn_anti_list = []
hn_slang_list = []
hn_font_list = []
normal_list = []

for r in clean_pool:
    t = r["raw_text"]
    nf = unicodedata.normalize("NFKC", t).translate(HOMO)
    low = nf.lower()

    # Judol promo check (verified patterns from our pool)
    if "tujajp" in low or "wd 37jt" in low:
        judol_obf_list.append((r, "judol_obfuscated", "Obfuscated TikTok judol promo (Unicode font / Zalgo / fake WD)"))
        continue
    if "mawartoto" in low:
        judol_plain_list.append((r, "judol_plain", "Plain TikTok judol promo naming MAWARTOTO"))
        continue

    # Anti-judol hard negatives
    if any(w in low for w in ["judol", "judi onl", "judi onglen", "jud0i", "judhoi", "judil", "main slot", "nawarin main slot", "situs2 itu", "situs judi", "bandar"]):
        if len(t.strip()) >= 15:
            hn_anti_list.append((r, "hard_negative_anti_judol", "Anti-judol / news / criticism comment mentioning judol or slot"))
            continue

    # Sarcastic jokes about judol raid on @inilahcom (NOT promoting any site)
    if "inilahcom" in r["source_url"] and any(w in low for w in ["depo", "wd ku"]):
        hn_anti_list.append((r, "hard_negative_anti_judol", "Sarcastic comment on police judol raid news (no site promo)"))
        continue

    # Hard negative slang (legit gaming/football/moto3 slang: gacor, hoki, menang, max, cuan, dewa)
    if re.search(r"\b(gacor+|hoki|cuan|dewa)\b", low) and not any(w in low for w in ["slot", "togel", "toto", "situs", "depo", "wd", "jp"]):
        if 12 <= len(t.strip()) <= 220 and not t.strip().startswith("@"):
            hn_slang_list.append((r, "hard_negative_slang", "Legitimate Indonesian slang (gacor/hoki/cuan/dewa) in sports/gaming/daily context"))
            continue

    # Hard negative stylized Unicode font or entity with numbers (non-gambling)
    if has_fancy_font(t) and 10 <= len(t.strip()) <= 200 and not any(w in low for w in ["tujajp", "wd", "jp", "slot", "toto", "gacor"]):
        # ensure Indonesian/ASCII-readable
        if re.search(r"[a-zA-Z]{3,}", nf):
            hn_font_list.append((r, "hard_negative_entity_or_font", "Normal TikTok comment using stylized Unicode font without gambling promo"))
            continue

    # Normal organic Indonesian comments across diverse videos
    if 20 <= len(t.strip()) <= 220 and not t.strip().startswith("@") and not re.search(r"http|www\.|bit\.ly", low):
        if any(w in low for w in ["indonesia", "timnas", "persib", "persija", "garuda", "main", "menang", "bagus", "keren", "semoga", "rakyat", "pemerintah", "polisi", "lagu", "enak", "bang", "min", "pak", "rakyat", "juara", "gokil", "mantap", "bener", "kalau", "kalo", "banget", "bgt"]):
            normal_list.append((r, "normal", "Organic Indonesian TikTok comment"))

print(f"Available -> judol_obf={len(judol_obf_list)}, judol_plain={len(judol_plain_list)}, "
      f"hn_anti={len(hn_anti_list)}, hn_slang={len(hn_slang_list)}, hn_font={len(hn_font_list)}, normal={len(normal_list)}")

# Select balanced set targeting ~130-140 rows (with source_url diversity for normal/slang)
selected = []
selected.extend(judol_obf_list)
selected.extend(judol_plain_list)
selected.extend(hn_anti_list[:20])
selected.extend(hn_slang_list[:25])
selected.extend(hn_font_list[:15])

# Pick diverse normal comments across different videos
normal_by_vid = {}
for item in normal_list:
    v = item[0]["source_url"]
    normal_by_vid.setdefault(v, []).append(item)

normal_picked = []
idx = 0
while len(normal_picked) < 70:
    added = False
    for v in sorted(normal_by_vid.keys()):
        if idx < len(normal_by_vid[v]):
            normal_picked.append(normal_by_vid[v][idx])
            added = True
            if len(normal_picked) >= 70:
                break
    if not added:
        break
    idx += 1

selected.extend(normal_picked)

# Write outputs/swarm/tiktok_candidates.csv
out_csv = r"outputs\swarm\tiktok_candidates.csv"
with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
    w.writerow(["comment_id", "platform", "source_url", "raw_text", "suggested_bucket", "notes_hint"])
    for i, (r, bucket, hint) in enumerate(selected, 1):
        w.writerow([
            f"tt_{r['cid']}",
            "TikTok",
            r["source_url"],
            r["raw_text"],
            bucket,
            hint,
        ])

# Summary
from collections import Counter
cnt = Counter(b for _, b, _ in selected)
print(f"\nWrote {len(selected)} rows to {out_csv}")
for k, v in sorted(cnt.items()):
    print(f"  {k}: {v}")
