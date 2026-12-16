import json, re, time, glob, requests

step_files = glob.glob(
    r"C:\Users\Fathan\.gemini\antigravity\brain\09beb2c9-6d2a-4436-8f4f-d8faa6260b50\.system_generated\steps\*\output.txt"
)

skip_users = {"betikake", "cbsnews", "enardo", "loveslot777", "thebigjackpot", "cowboyslots", "krackwins", "mothershipsg", "ngkoksongofficial", "vitamahjong_official", "zeus.officie_", "vinniebaite", "jackpotworldlive"}
vid_to_url = {}

for f in step_files:
    try:
        txt = open(f, "r", encoding="utf-8", errors="ignore").read()
        for user, vid in re.findall(r"https://(?:www\.)?tiktok\.com/@([A-Za-z0-9_.-]+)/video/(\d+)", txt):
            if user.lower() not in skip_users:
                vid_to_url[vid] = f"https://www.tiktok.com/@{user}/video/{vid}"
        for user, vid in re.findall(r"https://(?:www\.)?tokgauge\.com/@([A-Za-z0-9_.-]+)/video/(\d+)", txt):
            if user.lower() not in skip_users:
                vid_to_url.setdefault(vid, f"https://www.tiktok.com/@{user}/video/{vid}")
        # tikwm: prefer exact "- @author - Tikwm"
        for m in re.finditer(r" - @([A-Za-z0-9_.-]+) - Tikwm.*?https://(?:www\.)?tikwm\.com/video/(\d+)\.html", txt):
            user, vid = m.group(1), m.group(2)
            if user.lower() not in skip_users:
                vid_to_url[vid] = f"https://www.tiktok.com/@{user}/video/{vid}"
    except Exception:
        pass

pool_path = r"c:\Zero's Project\Pemteks_UAS Project\outputs\swarm\tiktok_raw_pool.jsonl"
existing_cids = set()
existing_rows = []
with open(pool_path, "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        vid = r["source_url"].rsplit("/video/", 1)[1]
        if vid in vid_to_url:
            r["source_url"] = vid_to_url[vid]  # fix any mismatched @author
        existing_cids.add(r["cid"])
        existing_rows.append(r)

fetched_vids = {r["source_url"].rsplit("/video/", 1)[1] for r in existing_rows}

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

new_rows = []
for vid, u in sorted(vid_to_url.items()):
    if vid in fetched_vids:
        continue
    cursor = 0
    pages = 0
    vid_new = 0
    while pages < 15:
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
    print(f"  {u} -> +{vid_new}")

all_rows = existing_rows + new_rows
with open(pool_path, "w", encoding="utf-8") as f:
    for row in all_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"Added {len(new_rows)}; total pool = {len(all_rows)}")
