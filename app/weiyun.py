import asyncio
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
WEIYUN_DISK_URL = "https://www.weiyun.com/disk"


class WeiyunAuthRequiredError(RuntimeError):
    pass


class WeiyunUploader:
    """Automates Tencent Weiyun upload & custom extract-code sharing via Playwright + local Chrome."""

    def __init__(self, studio_dir: Path):
        self.studio_dir = studio_dir
        self.profile_dir = studio_dir / "weiyun_profile"
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.debug_dir = studio_dir / "weiyun_debug"
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.qr_path = studio_dir / "weiyun_qr.png"

        self._lock = asyncio.Lock()
        self._login_status = "unknown"  # unknown | checking | waiting_qr | logged_in | expired | error
        self._login_message = "尚未检测微云登录态"
        self._qr_updated_at: Optional[int] = None
        self._qr_task: Optional[asyncio.Task] = None

    def get_status(self) -> Dict[str, Any]:
        return {
            "status": self._login_status,
            "message": self._login_message,
            "has_qr": self.qr_path.exists(),
            "qr_url": f"/api/weiyun/qr?t={self._qr_updated_at or int(time.time())}" if self.qr_path.exists() else None,
            "qr_updated_at": self._qr_updated_at,
        }

    async def _launch_context(self, pw, headless: bool = True):
        kwargs: Dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": headless,
            "viewport": {"width": 1366, "height": 880},
            "locale": "zh-CN",
            "args": [
                "--disable-blink-features=AutomationControlled",
                "--no-first-run",
                "--no-default-browser-check",
            ],
        }
        if Path(CHROME_BIN).exists():
            kwargs["executable_path"] = CHROME_BIN
        return await pw.chromium.launch_persistent_context(**kwargs)

    async def _is_logged_in(self, page) -> bool:
        url = page.url or ""
        if "login" in url or "xui.ptlogin2" in url or "open.weixin.qq.com" in url:
            return False
        # Check if disk UI elements exist (upload button or left sidebar "全部")
        for sel in (
            "text=上传",
            "text=新建",
            ".mod-sidebar",
            ".disk-main",
            "[class*='upload']",
        ):
            try:
                if await page.locator(sel).first.is_visible(timeout=1500):
                    # Ensure login modal isn't covering it
                    if await page.locator("iframe[src*='ptlogin'], iframe[src*='weixin'], .login-dialog").count() > 0:
                        if await page.locator("iframe[src*='ptlogin'], iframe[src*='weixin'], .login-dialog").first.is_visible():
                            return False
                    return True
            except Exception:
                pass
        return False

    async def check_login(self) -> Dict[str, Any]:
        from playwright.async_api import async_playwright

        if self._lock.locked():
            return self.get_status()

        async with self._lock:
            self._login_status = "checking"
            self._login_message = "正在检测本机微云持久会话状态..."
            try:
                async with async_playwright() as pw:
                    ctx = await self._launch_context(pw, headless=True)
                    try:
                        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
                        await page.goto(WEIYUN_DISK_URL, wait_until="domcontentloaded", timeout=30000)
                        await page.wait_for_timeout(3500)
                        if await self._is_logged_in(page):
                            self._login_status = "logged_in"
                            self._login_message = "微云已登录且会话有效"
                        else:
                            self._login_status = "expired"
                            self._login_message = "微云尚未登录或登录态已过期，请点击「刷新登录二维码」扫码。"
                    finally:
                        await ctx.close()
            except Exception as e:
                self._login_status = "error"
                self._login_message = f"检测异常：{e}"
        return self.get_status()

    async def start_remote_qr_login(self) -> Dict[str, Any]:
        """Launch headless Chrome, capture WeChat/QQ QR login screenshot, and wait up to 180s for scan."""
        if self._qr_task and not self._qr_task.done():
            self._qr_task.cancel()
            await asyncio.sleep(0.3)

        self._login_status = "waiting_qr"
        self._login_message = "正在拉取微云登录二维码..."

        ready_event = asyncio.Event()

        async def _qr_flow():
            from playwright.async_api import async_playwright

            async with self._lock:
                try:
                    async with async_playwright() as pw:
                        ctx = await self._launch_context(pw, headless=True)
                        try:
                            page = ctx.pages[0] if ctx.pages else await ctx.new_page()
                            await page.goto(WEIYUN_DISK_URL, wait_until="domcontentloaded", timeout=35000)
                            await page.wait_for_timeout(3500)

                            if await self._is_logged_in(page):
                                self._login_status = "logged_in"
                                self._login_message = "微云当前已处于登录状态，无需扫码！"
                                ready_event.set()
                                return

                            # Try clicking WeChat login tab if visible (WeChat cookies last much longer!)
                            for sel in ("text=微信登录", "text=微信", "[data-type='wx']", ".login-tab-wx"):
                                try:
                                    loc = page.locator(sel).first
                                    if await loc.is_visible(timeout=1500):
                                        await loc.click()
                                        await page.wait_for_timeout(2000)
                                        break
                                except Exception:
                                    pass

                            # Capture login dialog or full viewport so QR code is crystal clear
                            captured = False
                            for sel in (
                                ".login-dialog",
                                ".login-panel",
                                ".mod-login",
                                "iframe[src*='weixin']",
                                "iframe[src*='ptlogin']",
                            ):
                                try:
                                    loc = page.locator(sel).first
                                    if await loc.is_visible(timeout=1500):
                                        await loc.screenshot(path=str(self.qr_path))
                                        captured = True
                                        break
                                except Exception:
                                    pass
                            if not captured:
                                await page.screenshot(path=str(self.qr_path))

                            self._qr_updated_at = int(time.time())
                            self._login_status = "waiting_qr"
                            self._login_message = "请用手机微信/QQ 扫描下方二维码，并在手机端确认登录（3分钟内有效）"
                            ready_event.set()

                            # Poll up to 180s for login completion
                            deadline = time.time() + 180
                            while time.time() < deadline:
                                await page.wait_for_timeout(2500)
                                if await self._is_logged_in(page):
                                    self._login_status = "logged_in"
                                    self._login_message = "扫码登录成功！会话已持久化保存到本机。"
                                    return
                            self._login_status = "expired"
                            self._login_message = "二维码已超时，请重新点击「刷新登录二维码」。"
                        finally:
                            await ctx.close()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    self._login_status = "error"
                    self._login_message = f"获取二维码失败：{e}"
                    ready_event.set()

        self._qr_task = asyncio.create_task(_qr_flow())
        try:
            await asyncio.wait_for(ready_event.wait(), timeout=25)
        except asyncio.TimeoutError:
            pass
        return self.get_status()

    async def upload_and_share(
        self,
        local_file: Path,
        folder_path: List[str],
        extract_code: str = "chen",
        upload_name: Optional[str] = None,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        from playwright.async_api import async_playwright

        def log(msg: str):
            if log_cb:
                log_cb(msg)

        if not local_file.exists():
            raise FileNotFoundError(f"待上传文件不存在：{local_file}")

        # Optionally copy to temp with target upload_name so Weiyun filename is human-readable
        actual_upload_file = local_file
        temp_copy: Optional[Path] = None
        if upload_name and upload_name != local_file.name:
            temp_copy = self.debug_dir / upload_name
            import shutil
            shutil.copy2(local_file, temp_copy)
            actual_upload_file = temp_copy

        async with self._lock:
            try:
                async with async_playwright() as pw:
                    ctx = await self._launch_context(pw, headless=True)
                    try:
                        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
                        log("正在打开腾讯微云工作台...")
                        last_goto_err: Optional[Exception] = None
                        for attempt in range(2):
                            try:
                                await page.goto(WEIYUN_DISK_URL, wait_until="domcontentloaded", timeout=60000)
                                last_goto_err = None
                                break
                            except Exception as ge:
                                last_goto_err = ge
                                if attempt == 0:
                                    log("打开微云超时，正在自动重试一次...")
                                    await page.wait_for_timeout(2000)
                        if last_goto_err is not None:
                            raise RuntimeError(f"无法连接腾讯微云（{last_goto_err}），完整成片已保存在本机，可直接在左侧下载。")
                        await page.wait_for_timeout(3500)

                        if not await self._is_logged_in(page):
                            self._login_status = "expired"
                            self._login_message = "微云登录已过期，请在设置页点击「刷新登录二维码」扫码续期。"
                            await page.screenshot(path=str(self.debug_dir / "need_login.png"))
                            raise WeiyunAuthRequiredError(self._login_message)

                        self._login_status = "logged_in"

                        # 1. Navigate into fixed folder path: e.g. ["AI+小程序培训课件", "宣传", "寒假招生"]
                        for folder in folder_path:
                            log(f"正在进入微云目录：{folder}")
                            opened = False
                            for attempt in range(3):
                                # Double-click or click folder title
                                loc = page.locator(f"text={folder}").first
                                try:
                                    await loc.wait_for(state="visible", timeout=8000)
                                    await loc.dblclick()
                                    await page.wait_for_timeout(2000)
                                    # Verify breadcrumb contains folder name
                                    if await page.locator(f"text={folder}").count() > 0:
                                        opened = True
                                        break
                                except Exception:
                                    await page.wait_for_timeout(1200)
                            if not opened:
                                await page.screenshot(path=str(self.debug_dir / f"folder_miss_{folder}.png"))
                                raise RuntimeError(f"未能定位微云目录「{folder}」，请确认目录名称准确。")

                        # 2. Upload file via file chooser or hidden file input
                        log(f"开始上传视频至微云：{actual_upload_file.name}")
                        uploaded_triggered = False
                        try:
                            file_inputs = page.locator("input[type='file']")
                            if await file_inputs.count() > 0:
                                await file_inputs.first.set_input_files(str(actual_upload_file))
                                uploaded_triggered = True
                        except Exception:
                            pass

                        if not uploaded_triggered:
                            # First click upload trigger, then check if a file input appeared in DOM before waiting for chooser
                            clicked_upload = False
                            for btn_sel in ("button:has-text('上传')", "text=上传", "[title='上传']", ".mod-action-wrap button"):
                                try:
                                    loc = page.locator(btn_sel).first
                                    if await loc.is_visible(timeout=2000):
                                        await loc.click()
                                        clicked_upload = True
                                        await page.wait_for_timeout(800)
                                        break
                                except Exception:
                                    pass
                            file_inputs2 = page.locator("input[type='file']")
                            if await file_inputs2.count() > 0:
                                await file_inputs2.first.set_input_files(str(actual_upload_file))
                                uploaded_triggered = True
                            else:
                                try:
                                    async with page.expect_file_chooser(timeout=20000) as fc_info:
                                        sub_clicked = False
                                        for sub_sel in ("text=上传文件", "text=文件", "li:has-text('文件')"):
                                            try:
                                                sub = page.locator(sub_sel).first
                                                if await sub.is_visible(timeout=2000):
                                                    await sub.click()
                                                    sub_clicked = True
                                                    break
                                            except Exception:
                                                pass
                                        if not sub_clicked and not clicked_upload:
                                            raise RuntimeError("未在微云页面找到「上传」按钮")
                                    fc = await fc_info.value
                                    await fc.set_files(str(actual_upload_file))
                                    uploaded_triggered = True
                                except Exception as fe:
                                    await page.screenshot(path=str(self.debug_dir / "upload_btn_miss.png"))
                                    raise RuntimeError(f"触发微云文件选择失败（{fe}）。完整成片已保存在本机，可直接在左侧下载，或检查微云登录态后重试。")

                        # Wait for upload completion (up to 8 minutes for large MP4)
                        log("等待微云上传完成...")
                        target_stem = actual_upload_file.name
                        deadline = time.time() + 480
                        upload_done = False
                        while time.time() < deadline:
                            await page.wait_for_timeout(3000)
                            body_text = await page.inner_text("body")
                            if "上传完成" in body_text or "上传成功" in body_text:
                                upload_done = True
                                break
                            # Also check if file appears in list and no percentage progress bar remains
                            if target_stem in body_text and "%" not in body_text:
                                upload_done = True
                                break
                        if not upload_done:
                            await page.screenshot(path=str(self.debug_dir / "upload_timeout.png"))
                            raise RuntimeError("微云上传超时，请检查网络或微云容量。")

                        await page.wait_for_timeout(2000)
                        log("视频上传成功！正在创建分享链接并设置提取码...")

                        # 3. Locate uploaded file item, select it, and click Share
                        row = page.locator(f"text={target_stem}").first
                        await row.wait_for(state="visible", timeout=15000)
                        await row.click(button="right")
                        await page.wait_for_timeout(800)

                        share_clicked = False
                        for s_sel in ("text=分享", "button:has-text('分享')", "[title='分享']"):
                            try:
                                loc = page.locator(s_sel).first
                                if await loc.is_visible(timeout=2500):
                                    await loc.click()
                                    share_clicked = True
                                    break
                            except Exception:
                                pass
                        if not share_clicked:
                            await page.screenshot(path=str(self.debug_dir / "share_btn_miss.png"))
                            raise RuntimeError("已上传成功，但未定位到微云「分享」按钮。")

                        await page.wait_for_timeout(2000)

                        # 4. Enable / set custom extract code ("chen")
                        for pwd_trigger in ("text=自定义密码", "text=修改密码", "text=私密分享", "text=开启密码", "text=提取码"):
                            try:
                                loc = page.locator(pwd_trigger).first
                                if await loc.is_visible(timeout=1500):
                                    await loc.click()
                                    await page.wait_for_timeout(600)
                            except Exception:
                                pass

                        # Fill custom 4-char extract code
                        for inp_sel in (
                            "input[placeholder*='密码']",
                            "input[placeholder*='提取码']",
                            "input[maxlength='4']",
                            "input[type='text']",
                        ):
                            try:
                                loc = page.locator(inp_sel)
                                cnt = await loc.count()
                                for i in range(cnt):
                                    el = loc.nth(i)
                                    if await el.is_visible():
                                        val = await el.input_value()
                                        if not val.startswith("http"):
                                            await el.fill(extract_code)
                                            await page.wait_for_timeout(400)
                                            break
                            except Exception:
                                pass

                        # Click confirm / create share link button if present
                        for confirm_sel in ("button:has-text('保存')", "button:has-text('确定')", "button:has-text('创建链接')", "button:has-text('复制链接')"):
                            try:
                                loc = page.locator(confirm_sel).first
                                if await loc.is_visible(timeout=1500):
                                    await loc.click()
                                    await page.wait_for_timeout(1200)
                            except Exception:
                                pass

                        # 5. Extract https://share.weiyun.com/... URL from dialog text / inputs
                        await page.screenshot(path=str(self.debug_dir / "share_dialog.png"))
                        full_text = await page.inner_text("body")
                        m = re.search(r"https?://share\.weiyun\.com/[A-Za-z0-9_-]+", full_text)
                        share_url = m.group(0) if m else ""
                        if not share_url:
                            # Also inspect input values
                            inps = page.locator("input")
                            for i in range(await inps.count()):
                                try:
                                    v = await inps.nth(i).input_value()
                                    m2 = re.search(r"https?://share\.weiyun\.com/[A-Za-z0-9_-]+", v)
                                    if m2:
                                        share_url = m2.group(0)
                                        break
                                except Exception:
                                    pass

                        if not share_url:
                            raise RuntimeError("视频已上传到目标目录，但未能在弹窗中抓取到分享链接（已保存调试截图至 _studio/weiyun_debug/share_dialog.png）。")

                        result = {
                            "share_url": share_url,
                            "extract_code": extract_code,
                            "folder_path": folder_path,
                            "filename": actual_upload_file.name,
                            "uploaded_at": int(time.time()),
                        }
                        log(f"腾讯微云归档完成！链接：{share_url} · 提取码：{extract_code}")
                        return result
                    finally:
                        await ctx.close()
            finally:
                if temp_copy and temp_copy.exists():
                    temp_copy.unlink(missing_ok=True)
