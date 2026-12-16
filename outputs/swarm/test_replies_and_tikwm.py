import requests, json

headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"}

# 1. Test comment reply API
for vid in ["7621912935262194964", "7604465353187429653", "7692798154588081426"]:
    r = requests.get(f"https://www.tiktok.com/api/comment/list/?aid=1988&aweme_id={vid}&count=20&cursor=0", headers=headers, timeout=15).json()
    cmts = r.get("comments") or []
    rep_cmts = [c for c in cmts if c.get("reply_comment_total", 0) > 0]
    print(f"vid {vid}: {len(cmts)} top, {len(rep_cmts)} with replies")
    for c in rep_cmts[:3]:
        rr = requests.get(f"https://www.tiktok.com/api/comment/list/reply/?aid=1988&comment_id={c['cid']}&item_id={vid}&count=50&cursor=0", headers=headers, timeout=15).json()
        reps = rr.get("comments") or []
        print(f"  cid={c['cid']} -> {len(reps)} replies, sample={[x.get('text','')[:50] for x in reps[:3]]}")

# 2. Test tikwm public search API
for kw in ["timnas indonesia", "judol", "slot gacor", "viral indonesia"]:
    try:
        tr = requests.post("https://www.tikwm.com/api/feed/search", data={"keywords": kw, "count": 10, "cursor": 0}, headers=headers, timeout=15)
        print(f"tikwm search '{kw}': status={tr.status_code} len={len(tr.text)} preview={tr.text[:180]!r}")
    except Exception as e:
        print(f"tikwm err '{kw}': {e}")
