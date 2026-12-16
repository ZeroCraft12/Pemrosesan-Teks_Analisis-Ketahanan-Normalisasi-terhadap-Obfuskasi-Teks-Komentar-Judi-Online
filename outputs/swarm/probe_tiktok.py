from playwright.sync_api import sync_playwright
import requests

vurl = "https://www.tiktok.com/@kompascom/video/7655275017231420693"
vid = "7655275017231420693"

# 1. Test public comment API directly
api = f"https://www.tiktok.com/api/comment/list/?aid=1988&aweme_id={vid}&count=20&cursor=0"
r = requests.get(api, headers={
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Referer": vurl,
}, timeout=15)
print("Direct comment API:", r.status_code, len(r.text), repr(r.text[:250]))

# 2. Test Playwright on direct video URL
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(locale="id-ID")
    comment_responses = []
    def on_resp(resp):
        if "comment/list" in resp.url:
            try:
                comment_responses.append((resp.status, len(resp.text()), resp.text()[:300]))
            except Exception as e:
                comment_responses.append((resp.status, 0, str(e)))
    page.on("response", on_resp)
    page.goto(vurl, wait_until="domcontentloaded", timeout=25000)
    page.wait_for_timeout(6000)
    html = page.content()
    body_text = page.inner_text("body")
    print("Video page title:", page.title())
    print("Video HTML len:", len(html))
    print("Has captcha/verify:", ("captcha" in html.lower()), ("verify" in html.lower()))
    print("Has 'Log in to comment' or 'Masuk':", ("log in" in body_text.lower()), ("masuk" in body_text.lower()))
    comments = page.eval_on_selector_all("[data-e2e='comment-level-1']", "els => els.map(e => e.innerText)")
    print("DOM comments:", len(comments), comments[:3])
    print("Intercepted comment/list responses:", len(comment_responses), comment_responses[:2])
    print("Body preview:", repr(body_text[:400]))
    browser.close()
