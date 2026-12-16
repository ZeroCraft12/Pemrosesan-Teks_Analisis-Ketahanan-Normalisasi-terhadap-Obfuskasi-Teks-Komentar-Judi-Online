import json
import re
import unicodedata

rows = [json.loads(line) for line in open(r"c:\Zero's Project\Pemteks_UAS Project\outputs\swarm\tiktok_raw_pool.jsonl", encoding="utf-8")]
print("Total pool:", len(rows))

# Homoglyph map (subset for detection only)
HOMO = str.maketrans({
    "а":"a","А":"A","е":"e","Е":"E","о":"o","О":"O","р":"p","Р":"P","с":"c","С":"C",
    "у":"y","У":"Y","х":"x","Х":"X","і":"i","І":"I","ј":"j","к":"k","К":"K",
    "м":"m","М":"M","н":"h","Н":"H","т":"t","Т":"T","в":"b","В":"B",
    "α":"a","β":"b","ε":"e","ι":"i","κ":"k","ο":"o","ρ":"p","τ":"t","υ":"u","χ":"x",
    "0":"o","1":"i","3":"e","4":"a","5":"s","7":"t","8":"b",
})

def has_fancy_unicode(s):
    for ch in s:
        o = ord(ch)
        if (0x1D400 <= o <= 0x1D7FF) or (0x0400 <= o <= 0x04FF) or (0x0370 <= o <= 0x03FF) or (0xFF01 <= o <= 0xFF5E) or (0x24B6 <= o <= 0x24E9) or (0x1F100 <= o <= 0x1F1FF):
            return True
    return False

def norm_aggressive(s):
    s = unicodedata.normalize("NFKC", s).translate(HOMO).lower()
    return re.sub(r"[^a-z0-9]+", "", s)

def norm_basic(s):
    return unicodedata.normalize("NFKC", s).translate(HOMO).lower()

judol_kw = re.compile(r"(slot|gacor|maxwin|scatter|jackpot|togel|toto|zeus|mahjong|olympus|pragmatic|\bwd\b|depo|deposit|\bbet\b|judi|judol|casino|rtp|bonanza|77\b|88\b|99\b|168\b|777\b|888\b|4d\b|303\b|138\b|hoki|jp\b|pecah|cuan|link\s*bio|situs|garansi|modal\s*\d+|anti\s*rungkad|rungkad)", re.I)
judol_agg = re.compile(r"(slot|gacor|maxwin|scatter|jackpot|togel|toto|pragmatic|judol|bonanza|antirungkad|wd\d+jt|jp\d+jt|depo\d+k|situsgacor|linkbio)")
slang_kw = re.compile(r"\b(gacor|menang|hoki|max|cuan|dewa|jp|wd|gas|mantap|keren|juara|gg|mvp|savage)\b", re.I)
anti_kw = re.compile(r"(judol|judi online|slot|blokir|korban|komdigi|kominfo|polisi|tangkap|penjara|haram|rusak|bot\b|spam|jangan main|stop jud|brantas|berantas|bandar)", re.I)

fancy_hits = []
judol_hits = []
anti_hits = []
slang_hits = []

for r in rows:
    t = r["raw_text"]
    nb = norm_basic(t)
    na = norm_aggressive(t)
    if has_fancy_unicode(t):
        fancy_hits.append(r)
    if judol_kw.search(nb) or judol_agg.search(na):
        judol_hits.append(r)
    if anti_kw.search(nb):
        anti_hits.append(r)
    if slang_kw.search(nb):
        slang_hits.append(r)

print(f"fancy_unicode: {len(fancy_hits)}")
print(f"judol_hits: {len(judol_hits)}")
print(f"anti_hits: {len(anti_hits)}")
print(f"slang_hits: {len(slang_hits)}")

print("\n--- fancy_unicode (up to 40) ---")
for r in fancy_hits[:40]:
    print(f"  [{r['source_url']}] {r['raw_text']!r}")

print("\n--- judol_hits (up to 60) ---")
for r in judol_hits[:60]:
    print(f"  [{r['source_url']}] {r['raw_text']!r}")
