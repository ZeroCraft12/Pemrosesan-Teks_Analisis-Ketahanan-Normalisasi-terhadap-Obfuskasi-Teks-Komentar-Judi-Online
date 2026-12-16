import json
import re
import glob
import time
import requests

# Extract all tiktok video URLs from the agent-reach search outputs
urls = set()
for f in [
    r"C:\Users\Fathan\.gemini\antigravity\brain\09beb2c9-6d2a-4436-8f4f-d8faa6260b50\.system_generated\steps\54\output.txt",
    r"C:\Users\Fathan\.gemini\antigravity\brain\09beb2c9-6d2a-4436-8f4f-d8faa6260b50\.system_generated\steps\55\output.txt",
    r"C:\Users\Fathan\.gemini\antigravity\brain\09beb2c9-6d2a-4436-8f4f-d8faa6260b50\.system_generated\steps\56\output.txt",
    r"C:\Users\Fathan\.gemini\antigravity\brain\09beb2c9-6d2a-4436-8f4f-d8faa6260b50\.system_generated\steps\57\output.txt",
]:
    try:
        txt = open(f, "r", encoding="utf-8", errors="ignore").read()
        for m in re.findall(r"https://www\.tiktok\.com/@[A-Za-z0-9_.-]+/video/\d+", txt):
            urls.add(m)
    except Exception as e:
        print("err", f, e)

print(f"Found {len(urls)} unique TikTok video URLs:")
for u in sorted(urls):
    print(" ", u)

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
}

total_comments = 0
for u in sorted(urls):
    vid = u.rsplit("/video/", 1)[1]
    api = f"https://www.tiktok.com/api/comment/list/?aid=1988&aweme_id={vid}&count=50&cursor=0"
    try:
        r = requests.get(api, headers={**headers, "Referer": u}, timeout=15)
        if r.status_code == 200 and r.text.strip():
            data = r.json()
            cmts = data.get("comments") or []
            print(f"  {u} -> {len(cmts)} comments (has_more={data.get('has_more')}, total={data.get('total')})")
            total_comments += len(cmts)
        else:
            print(f"  {u} -> status={r.status_code} len={len(r.text)}")
    except Exception as e:
        print(f"  {u} -> err={e}")
    time.sleep(0.4)

print("Total comments fetched in first page pass:", total_comments)
