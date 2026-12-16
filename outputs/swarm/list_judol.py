import json, re, unicodedata

rows = [json.loads(l) for l in open(r"outputs\swarm\tiktok_raw_pool.jsonl", encoding="utf-8")]
HOMO = str.maketrans({
    "а":"a","А":"A","е":"e","Е":"E","о":"o","О":"O","р":"p","Р":"P","с":"c","С":"C",
    "у":"y","У":"Y","х":"x","Х":"X","і":"i","І":"I","ј":"j","к":"k","К":"K",
    "м":"m","М":"M","н":"h","Н":"H","т":"t","Т":"T","в":"b","В":"B",
    "α":"a","β":"b","ε":"e","ι":"i","κ":"k","ο":"o","ρ":"p","τ":"t","υ":"u","χ":"x",
})
pat = re.compile(r"(\bwd\b|\bjp\b|depo|deposit|slot|maxwin|scatter|togel|toto|zeus|mahjong|olympus|cari di google|ketik di google|link\s*bio|garansi|rungkad|jackpot|pragmatic|77\b|88\b|99\b|168\b|777\b|888\b|4d\b|303\b|138\b|situs|bonanza|spin|bet\b)", re.I)
agg = re.compile(r"(toto|slot|maxwin|gacor|scatter|pragmatic|judol|bonanza|antirungkad|caridigoogle|ketikdigoogle|linkbio|wd\d+jt|jp\d+jt|depo\d+k|situs)", re.I)

hits = []
for r in rows:
    t = unicodedata.normalize("NFKC", r["raw_text"]).translate(HOMO)
    ta = re.sub(r"[^a-z0-9]+", "", t.lower())
    if pat.search(t) or agg.search(ta):
        hits.append((r["source_url"], r["raw_text"]))

print("Total matches:", len(hits))
for u, t in hits:
    parts = u.split("/")
    print(f"[{parts[-3]}/{parts[-1]}] {t!r}")
