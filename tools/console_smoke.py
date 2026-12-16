"""Optional Chromium smoke test using only an ephemeral offline console."""

from pathlib import Path
import shutil
import threading
import time

from playwright.sync_api import expect, sync_playwright

from stator_teleop.cli.console.server import Cameras, ConsoleServer, demo_console


def main() -> None:
    with (
        ConsoleServer(0, demo_console(), Cameras(None), "", "demo") as http,
        sync_playwright() as pw,
    ):
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:
            browser = pw.chromium.launch(
                executable_path=shutil.which("google-chrome")
                or shutil.which("chromium"),
                headless=True,
            )
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            expect(page.locator(".value")).to_have_count(54)
            expect(page.locator(".view:not(:disabled)")).to_have_count(3)
            page.locator(".view").first.click()
            expect(page.locator("#zoom")).to_be_visible()
            page.keyboard.press("Escape")
            page.locator("#left_fr3v2_joint1").fill("0.24")
            page.locator("#r_pinky_dip").fill("0.25")
            page.locator("#apply").click()
            expect(page.locator(".change")).to_have_count(2)
            # Hold one old state reply until the move has invalidated it. The next
            # poll must still arrive and update feedback without a page reload.
            delayed = []
            page.route("**/api/v1/state", lambda route: delayed.append(route), times=1)
            with page.expect_request("**/api/v1/state"):
                pass
            page.locator("#send").click()
            expect(page.locator("#message")).to_contain_text("已应用")
            with page.expect_request("**/api/v1/state", timeout=4000):
                delayed[0].continue_()
            page.locator("#deg").click()
            expect(page.locator("#r_pinky_dip")).to_have_value("14.32")
            page.locator("#r_pinky_dip").fill("999")
            expect(page.locator("#apply")).to_be_disabled()
            page.locator("#reset").click()
            expect(page.locator("#r_pinky_dip")).to_have_value("14.32")
            for width, height in [(1280, 720), (390, 844)]:
                page.set_viewport_size({"width": width, "height": height})
                assert page.evaluate("document.documentElement.scrollWidth") <= width
            # Model the browser boundary only. A live view must reject static
            # fixture stamps, including after pausing or changing the server.
            sources = ["cam_wrist_left", "cam_head", "cam_wrist_right"]
            fixture = (
                Path(__file__).resolve().parents[1]
                / "src/stator_teleop/cli/console/static/cam_head.jpg"
            ).read_bytes()
            page.route(
                "**/api/v1/state",
                lambda r: r.fulfill(
                    json={
                        "mode": "cameras",
                        "cameras": sources,
                        "sample": None,
                        "seq": time.monotonic_ns() // 1000,
                    }
                ),
            )
            valid_stamp = False

            def image_reply(route):
                route.fulfill(
                    content_type="image/jpeg",
                    body=fixture,
                    headers={
                        "X-Frame-Ns": str(time.monotonic_ns())
                        if valid_stamp
                        else "demo"
                    },
                )

            page.route("**/api/v1/cameras/*", image_reply)
            page.reload()
            expect(page.locator("#mode")).to_have_text("只读预览")
            expect(page.locator("#apply")).to_be_hidden()
            expect(page.locator("#stop")).to_be_hidden()
            expect(page.locator(".frame-error").first).to_contain_text("无效")
            expect(page.locator(".view:enabled")).to_have_count(0)
            valid_stamp = True
            expect(page.locator("#status")).to_have_text("3 / 3 路在线")
            page.locator("#pause").click()
            expect(page.locator("#status")).to_have_text("已暂停")
            valid_stamp = False
            page.locator("#pause").click()
            expect(page.locator(".view:enabled")).to_have_count(0)
            expect(page.locator(".frame-error").first).to_contain_text("无效")
            assert not errors, errors
            browser.close()
            print(
                "OK: 54 axes, 3 cameras, zoom, delayed state, mixed move, units, reset, desktop/mobile, preview source switch, resume"
            )
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
