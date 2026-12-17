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
            expect(page.locator(".view video:visible")).to_have_count(3, timeout=7500)
            expect(page.locator("#videoNote")).to_contain_text("WebRTC")
            assert page.evaluate("document.documentElement.scrollHeight") <= 720
            page.locator(".view").first.click()
            expect(page.locator("#zoom")).to_be_visible()
            expect(page.locator("#largeVideo")).to_be_visible()
            expect(page.locator("#largeVideo")).to_have_js_property("readyState", 4)
            assert page.evaluate(
                "document.querySelector('#largeVideo').srcObject === document.querySelector('.view video').srcObject"
            )
            page.keyboard.press("Escape")
            page.locator("#pause").click()
            expect(page.locator(".view video").first).to_have_js_property(
                "paused", True
            )
            page.locator("#pause").click()
            expect(page.locator(".view video:visible")).to_have_count(3)
            expect(page.locator("#frame")).to_have_value("cam_head")
            page.locator("#m").click()
            x = float(page.locator("#left-X").input_value())
            page.locator("#mm").click()
            assert abs(float(page.locator("#left-X").input_value()) - 1000 * x) < 0.02
            page.get_by_label("left X 加", exact=True).click()
            expect(page.locator(".left .ik")).to_contain_text("可达")
            page.locator(".left .solved summary").click()
            expect(page.locator(".left .deltaBar span")).to_have_count(7)
            page.locator("#apply").click()
            expect(page.locator(".change")).to_have_count(7)
            expect(page.locator("#changes")).to_contain_text("ΔRoll")
            page.keyboard.press("Escape")
            expect(page.locator("#confirm")).to_be_hidden()
            page.locator("#apply").click()
            page.locator("#send").click()
            expect(page.locator("#message")).to_contain_text("已应用")
            page.locator("#frame").select_option("arm_base")
            page.locator("#right-Z").fill("9000")
            expect(page.locator(".right .ik")).to_contain_text("受限")
            expect(page.locator("#apply")).to_be_disabled()
            page.locator(".right .cartesian .text").click()
            page.locator("#jointMode").click()
            page.locator(".left .fingers summary").click()
            page.locator(".right .fingers summary").click()
            assert page.evaluate("document.documentElement.scrollHeight") <= 720
            assert page.evaluate(
                "(() => { const p = document.getElementById('panels'); return p.scrollHeight <= p.clientHeight; })()"
            )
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
            # Live control: start -> direct slider & mouse joystick without confirm dialog
            page.locator("#liveToggle").click()
            expect(page.locator("#liveToggle")).to_have_text("停止控制")
            expect(page.locator("#apply")).to_be_hidden()
            page.locator("#poseMode").click()
            before_x = float(page.locator("#left-X").input_value())
            page.get_by_label("left X 加", exact=True).click()
            page.wait_for_timeout(120)
            after_x = float(page.locator("#left-X").input_value())
            assert abs((after_x - before_x) - 5.0) < 0.5
            page.locator("#joyMode").click()
            expect(page.locator(".left .joyPad")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollHeight") <= 720
            assert page.evaluate(
                "(() => { const p = document.getElementById('panels'); return p.scrollHeight <= p.clientHeight; })()"
            )
            pad_box = page.locator(".left .joyPad").bounding_box()
            assert pad_box is not None
            cx = pad_box["x"] + pad_box["width"] / 2
            cy = pad_box["y"] + pad_box["height"] / 2
            readout_before = page.locator(".left .joyReadout").text_content()
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 36, cy)
            page.wait_for_timeout(160)
            page.mouse.up()
            readout_after = page.locator(".left .joyReadout").text_content()
            assert readout_after != readout_before
            # Hand presets: save with name & note, apply directly in live mode, manage & delete
            page.locator("#r_pinky_dip").fill("10")
            page.wait_for_timeout(120)
            page.get_by_label("right 保存当前手形", exact=True).click()
            expect(page.locator("#presetDialog")).to_be_visible()
            page.locator("#presetName").fill("测试手形")
            page.locator("#presetNote").fill("小指微弯备注")
            page.locator("#presetSide").select_option("any")
            page.locator("#presetSaveBtn").click()
            expect(page.locator("#presetDialog")).to_be_hidden()
            expect(page.get_by_label("left 手形预设", exact=True)).to_contain_text(
                "测试手形 · 小指微弯备注"
            )
            page.get_by_label("left 应用手形预设", exact=True).click()
            expect(page.locator("#message")).to_contain_text("已应用手形预设")
            page.get_by_label("left 管理手形预设", exact=True).click()
            expect(page.locator("#presetManager")).to_be_visible()
            expect(page.locator("#presetList")).to_contain_text("小指微弯备注")
            page.locator("#presetList .dangerBtn").first.click()
            expect(page.locator("#presetList")).to_contain_text("还没有保存")
            page.locator("#presetMgrClose").click()
            page.locator("#liveToggle").click()
            expect(page.locator("#liveToggle")).to_have_text("开始控制")
            for width, height in [(1280, 720), (390, 844)]:
                page.set_viewport_size({"width": width, "height": height})
                assert page.evaluate("document.documentElement.scrollWidth") <= width
            page.route(
                "**/api/v1/webrtc/offer",
                lambda route: route.fulfill(status=503, json={"error": "offline"}),
            )
            page.reload()
            expect(page.locator(".view img:visible")).to_have_count(3)
            expect(page.locator("#videoNote")).to_contain_text("HTTP JPEG")
            page.unroute("**/api/v1/webrtc/offer")
            expect(page.locator(".view video:visible")).to_have_count(3, timeout=16000)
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
            outage = False

            def image_reply(route):
                if outage:
                    return route.fulfill(status=503, json={"error": "missing RGB"})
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
            outage = True
            page.wait_for_timeout(350)
            expect(page.locator(".view img:visible")).to_have_count(3)
            expect(page.locator(".frame-error").first).to_contain_text("missing RGB")
            outage = False
            expect(page.locator("#status")).to_have_text("3 / 3 路在线")
            page.locator("#pause").click()
            expect(page.locator("#status")).to_have_text("已暂停")
            valid_stamp = False
            page.locator("#pause").click()
            expect(page.locator(".view:enabled")).to_have_count(0)
            expect(page.locator(".frame-error").first).to_contain_text("无效")
            observed = demo_console().state()
            started = time.monotonic()

            def telemetry(route):
                age = time.monotonic() - started
                route.fulfill(
                    json=observed
                    | dict(
                        mode="cameras",
                        sample=None,
                        cameras=sources,
                        seq=time.monotonic_ns() // 1000,
                        group_age_s={key: age for key in observed["groups"]},
                        max_age_s=1.5,
                    )
                )

            page.route("**/api/v1/state", telemetry)
            page.reload()
            expect(page.locator("#left-X")).to_be_disabled()
            expect(page.locator("#left-X")).not_to_have_value("")
            expect(page.locator("#left-X")).to_have_value("")
            expect(page.locator("#apply")).to_be_hidden()
            assert page.evaluate("document.documentElement.scrollWidth") <= 390
            assert not errors, errors
            browser.close()
            print(
                "OK: pose IK, rejection, 54 axes, 3 WebRTC cameras, shared zoom, HTTP JPEG fallback, reconnect, transient and sustained loss, delayed state, mixed move, units, reset, desktop/mobile, preview source switch, resume, telemetry expiry"
            )
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
