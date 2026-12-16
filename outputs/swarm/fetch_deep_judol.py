import json, re, time, unicodedata, requests

pool_path = r"c:\Zero's Project\Pemteks_UAS Project\outputs\swarm\tiktok_raw_pool.jsonl"
existing_cids = set()
existing_rows = []
with open(pool_path, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        existing_cids.add(r["cid"])
        existing_rows.append(r)

# High-volume unmoderated Indonesian viral videos to paginate deeper
target_videos = [
    "https://www.tiktok.com/@fujiiian/video/7621912935262194964",
    "https://www.tiktok.com/@fujiiian/video/7651906539825007893",
    "https://www.tiktok.com/@fujiiian/video/7708792421299014933",
    "https://www.tiktok.com/@fujiiian/video/7709079162723634440",
    "https://www.tiktok.com/@fujiiian/video/7711693755098696980",
    "https://www.tiktok.com/@indosiar_sports/video/7604465353187429653",
    "https://www.tiktok.com/@netral_indonesia/video/7692798154588081426",
    "https://www.tiktok.com/@sall.garuda/video/7693253451270130965",
    "https://www.tiktok.com/@sanzucc/video/7693234076391673095",
    "https://www.tiktok.com/@urehena1/video/7693303141936221461",
    "https://www.tiktok.com/@sewaktu.com/video/7693446308673146164",
    "https://www.tiktok.com/@inilahcom/video/7694220916603079957",
    "https://www.tiktok.com/@isseinugrohonew/video/7687936826409061652",
]

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

new_rows = []
for u in target_videos:
    vid = u.rsplit("/video/", 1)[1]
    cursor = 400  # start deeper than first 20 pages
    pages = 0
    vid_new = 0
    while pages < 60:  # up to cursor ~1600
        api = f"https://www.tiktok.com/api/comment/list/?aid=1988&aweme_id={vid}&count=20&cursor={cursor}"
        try:
            r = requests.get(api, headers={**headers, "Referer": u}, timeout=12)
            if r.status_code != 200 or not r.text.strip():
                break
            data = r.json()
            cmts = data.get("comments") or []
            if not cmts:
                break
            for c in cmts:
                cid = str(c.get("cid", ""))
                text = c.get("text", "")
                if not cid or not text or cid in existing_cids:
                    continue
                existing_cids.add(cid)
                new_rows.append({
                    "cid": cid,
                    "source_url": u,
                    "raw_text": text,
                    "nickname": (c.get("user") or {}).get("nickname", ""),
                    "digg_count": c.get("digg_count", 0),
                })
                vid_new += 1
            if not data.get("has_more"):
                break
            cursor = data.get("cursor", cursor + len(cmts))
            pages += 1
            time.sleep(0.15)
        except Exception:
            break
    print(f"  {u} -> +{vid_new} deep comments")

all_rows = existing_rows + new_rows
with open(pool_path, "w", encoding="utf-8") as f:
    for row in all_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"Added {len(new_rows)} deep comments; total pool = {len(all_rows)}")
