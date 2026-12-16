import json, re, unicodedata, csv

rows = [json.loads(l) for l in open(r"outputs\swarm\tiktok_raw_pool.jsonl", encoding="utf-8")]
print("Total pool:", len(rows))

# Load gold_standard_labeled.csv raw_text for anti-leakage check
gold_texts = set()
with open(r"data\processed\gold_standard_labeled.csv", "r", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for r in reader:
        if r.get("raw_text"):
            gold_texts.add(r["raw_text"].strip())
print("Gold standard unique raw_texts:", len(gold_texts))

HOMO = str.maketrans({
    "а":"a","А":"A","е":"e","Е":"E","о":"o","О":"O","р":"p","Р":"P","с":"c","С":"C",
    "у":"y","У":"Y","х":"x","Х":"X","і":"i","І":"I","ј":"j","к":"k","К":"K",
    "м":"m","М":"M","н":"h","Н":"H","т":"t","Т":"T","в":"b","В":"B",
    "α":"a","β":"b","ε":"e","ι":"i","κ":"k","ο":"o","ρ":"p","τ":"t","υ":"u","χ":"x",
})

# Broad judol promo finder
judol_pat = re.compile(
    r"(tujajp|mawartoto|cari di google|ketik di google|link\s*bio|cek\s*bio|"
    r"\bwd\b.*\d|\d.*\bwd\b|\bjp\b.*\d|\d.*\bjp\b|"
    r"\bdepo\b|\bdeposit\b|maxwin|scatter|pragmatic|togel|\btoto\b|"
    r"situs\s*(?:gacor|resmi|terpercaya|slot)|slot\s*(?:gacor|online|resmi)|"
    r"modal\s*(?:kecil|receh|10k|20k|50k)|anti\s*rungkad|garansi\s*(?:kekalahan|wd)|"
    r"[a-z]{3,}(?:77|88|99|138|168|303|4d|toto|slot|bet)\b)",
    re.I,
)

for r in rows:
    t = r["raw_text"]
    nf = unicodedata.normalize("NFKC", t).translate(HOMO)
    if judol_pat.search(nf):
        # skip obvious non-ID or anti-judol
        if "iamajmontano" in r["source_url"]:
            continue
        print(f"[{r['source_url']}] {t[:180]!r}")
