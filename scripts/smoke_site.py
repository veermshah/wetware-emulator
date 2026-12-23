"""Open the built site in Chromium and use it: bench, experiments, editor, export.

python scripts/build_site.py
pip install playwright && playwright install chromium
python scripts/smoke_site.py
"""

from __future__ import annotations

import functools
import http.server
import os
import re
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

from wetware import load_hdf5

SITE = Path(__file__).resolve().parents[1] / "site"


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


def experiment(page: Page, name: str) -> str:
    page.click(f"[data-x={name}]")
    page.wait_for_function("!document.querySelector('.wb-go').disabled", timeout=120_000)
    return page.inner_text(".wb-say")


def main() -> None:
    handler = functools.partial(Quiet, directory=str(SITE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("requestfailed", lambda r: errors.append(f"failed: {r.url}"))
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        page.wait_for_selector(".wb-lamp.live", timeout=120_000)

        tired = experiment(page, "tire")
        slow, fast, faster = map(float, re.findall(r"(\d+\.\d)", tired))
        assert fast < slow / 2 and faster < slow / 2, tired
        assert "exceeds the 50 µA limit" in experiment(page, "unsafe")
        assert "51 days old" in experiment(page, "old")

        page.click("[data-script=unsafe_pulses]")
        page.wait_for_function("document.getElementById('code').value.includes('mistakes')")
        page.click("#run")
        page.wait_for_function(
            "document.getElementById('out').textContent.includes('pulses scheduled: 0')",
            timeout=120_000,
        )
        with page.expect_download() as d, tempfile.TemporaryDirectory() as td:
            page.click("[data-do=recording]")
            path = Path(td) / "r.h5"
            d.value.save_as(path)
            assert load_hdf5(path).n_electrodes == 64
        assert not errors, errors
        browser.close()
    print("site works:", tired)


if __name__ == "__main__":
    main()
