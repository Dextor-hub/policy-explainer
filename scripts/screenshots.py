"""README screenshots.

    streamlit run ui/app.py --server.port 8504 --server.headless true
    python scripts/screenshots.py
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:8504"
OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

SHOTS = [
    # (file, policy name to pick, question, hindi on?)
    ("cosmetic-no-hindi.png", "Arogya Sanjeevani", "Is cosmetic surgery covered?", True),
    ("waiting-period.png", "Arogya Sanjeevani", "Is hernia surgery covered in the first year of the policy?", False),
    ("tv-short-circuit.png", "Bharat Griha Raksha", "My TV was damaged by a short circuit. Is that covered?", False),
    ("out-of-scope.png", "Saral Suraksha", "Is my laptop covered if it gets stolen?", False),
]


def idle(page, ms=1500):
    page.wait_for_timeout(ms)
    page.wait_for_function("!document.querySelector('[data-testid=stStatusWidget]')", timeout=300_000)
    page.wait_for_timeout(500)


with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=2)
    page.goto(URL)
    page.get_by_text("Your question").wait_for(timeout=300_000)
    idle(page, 3000)
    hindi_on = False
    for name, policy, question, hindi in SHOTS:
        page.locator("[data-testid=stSidebar] [data-testid=stSelectbox]").first.click()
        page.keyboard.type(policy)
        page.keyboard.press("Enter")
        idle(page)
        if hindi != hindi_on:
            page.locator("[data-testid=stSidebar]").get_by_text("Also answer in Hindi").click()
            hindi_on = hindi
            idle(page)
        box = page.get_by_label("Your question")
        box.fill(question)
        box.press("Enter")
        idle(page, 2500)
        page.screenshot(path=OUT / name, full_page=True)
        print("saved", name)
    b.close()
