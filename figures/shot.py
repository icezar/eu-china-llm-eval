import os, sys
from playwright.sync_api import sync_playwright
d = os.path.join(os.path.dirname(os.path.abspath(__file__)))
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(device_scale_factor=2, viewport={"width": 1200, "height": 900})
    for f in sorted(x for x in os.listdir(d) if x.endswith(".html")):
        pg.goto("file://" + os.path.join(d, f)); pg.locator("svg").screenshot(path=os.path.join(d, f[:-5] + ".png"))
    b.close()
