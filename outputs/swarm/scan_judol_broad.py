import json, re, unicodedata

rows = [json.loads(l) for l in open(r"outputs\swarm\tiktok_raw_pool.jsonl", encoding="utf-8")]
# Check for any comment with:
# - mathematical alphanumeric / fullwidth / circled / zalgo combining marks >= 3
# - or google / bio / mawartoto / tujajp / toto / 4d / wd / jp / slot / maxwin / scatter / depo / rungkad / jackpot / gacor + site/number
def is_sus_judol(t):
    nf = unicodedata.normalize("NFKC", t)
    low = nf.lower()
    # combining marks (zalgo)
    comb = sum(1 for c in t if unicodedata.category(c) == "Mn")
    if comb >= 5:
        return "zalgo"
    if any(w in low for w in ["tujajp", "mawartoto", "cari di google", "ketik di google", "link di bio", "cek bio", "cek profil", "depo", "maxwin", "scatter", "pragmatic", "togel", "jackpot"]):
        return "kw"
    if re.search(r"\b(wd|jp)\b.*\d|\d.*\b(wd|jp)\b", low):
        return "wd_jp_num"
    if re.search(r"[a-z]{3,}(77|88|99|138|168|303|4d|toto|slot|bet)\b", low) and not re.search(r"^(user|@)", low):
        return "brand"
    return None

hits = []
for r in rows:
    why = is_sus_judol(r["raw_text"])
    if why:
        hits.append((why, r["source_url"], r["raw_text"]))

print("Suspected judol hits:", len(hits))
for why, u, t in hits:
    print(f"  [{why}] [{u.split('/')[-3]}/{u.split('/')[-1]}] {t[:180]!r}")
