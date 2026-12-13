"""Take README screenshots of your running app (replaces the ones in docs/screenshots).

    pip install playwright && python -m playwright install chromium
    python app.py                          # in another terminal
    python -m tools.screenshots --query "a dog playing in the park"

The Ask AI shots send 2 messages to Gemini; the approval card is shown but nothing is saved.
"""
import argparse
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "screenshots")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:5000")
    ap.add_argument("--query", default="a dog playing in the park")
    ap.add_argument("--photo", default=None, help="file name for the photo page (default: first photo on Explore)")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    os.makedirs(OUT, exist_ok=True)
    B = args.base.rstrip("/")

    with sync_playwright() as p:
        browser = p.chromium.launch()

        def page(theme, w=1440, h=900, scale=1):
            ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=scale)
            ctx.add_init_script(f"try{{localStorage.setItem('vd-theme','{theme}')}}catch(e){{}}")
            return ctx.new_page()

        def shot(pg, name):
            pg.screenshot(path=os.path.join(OUT, f"{name}.jpg"), type="jpeg", quality=82)
            print("saved", name)

        pg = page("dark")
        pg.goto(B + "/filter"); pg.wait_for_timeout(1500)
        photo = f"/photo/{args.photo}" if args.photo else pg.eval_on_selector(
            "a[href^='/photo/']", "a => a.getAttribute('href')")
        pg.goto(B + "/"); pg.wait_for_timeout(2500); shot(pg, "home")
        pg.goto(B + "/assistant"); pg.wait_for_timeout(1000)
        pg.fill("#q-empty", args.query); pg.press("#q-empty", "Enter")
        pg.wait_for_selector(".msg.assistant, .msg.err", timeout=90000); pg.wait_for_timeout(2000)
        shot(pg, "ask_results")
        pg.fill("#q-chat", "Save these as an album"); pg.press("#q-chat", "Enter")
        pg.wait_for_selector(".approval, .msg.err, .msg.assistant >> nth=1", timeout=90000); pg.wait_for_timeout(1500)
        shot(pg, "ask_approval")
        pg.goto(B + "/albums"); pg.wait_for_timeout(1500); shot(pg, "albums")
        first_album = pg.eval_on_selector_all("a[href^='/my-album/'], a[href^='/album/']",
                                              "as => as.length ? as[0].getAttribute('href') : null")
        if first_album:
            pg.goto(B + first_album); pg.wait_for_timeout(1500); shot(pg, "album")
        pg.goto(B + "/filter"); pg.wait_for_timeout(1500); shot(pg, "explore")
        pg.goto(B + photo); pg.wait_for_timeout(1500); shot(pg, "photo")
        pg.goto(B + "/dashboard"); pg.wait_for_timeout(2500); shot(pg, "logbook")

        pg = page("light")
        pg.goto(B + "/"); pg.wait_for_timeout(2500); shot(pg, "home_light")
        pg.goto(B + photo); pg.wait_for_timeout(1500); shot(pg, "photo_light")

        pg = page("dark", 390, 844, 2)
        pg.goto(B + "/"); pg.wait_for_timeout(2500); shot(pg, "phone_home")
        browser.close()


if __name__ == "__main__":
    main()
