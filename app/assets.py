import json
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

UPLOAD_ARCHIVE_DIR = Path(
    "/Users/watson/.gemini/antigravity/brain/4c0fb154-4670-46cb-8de9-4a1ec7e2ceb7/.user_uploaded"
)

VALID_CATEGORIES = ("avatars", "outfits", "voices", "evidence", "cover_refs")


class AssetManager:
    def __init__(self, studio_dir: Path, workspace_root: Path, *, personal_seeds: bool = True):
        self.studio_dir = studio_dir
        self.workspace_root = workspace_root
        self.assets_dir = studio_dir / "assets"
        for cat in VALID_CATEGORIES:
            (self.assets_dir / cat).mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.assets_dir / "catalog.json"
        if personal_seeds:
            self._ensure_seeded()
            self._ensure_default_cover_ref()
        elif not self.catalog_path.exists():
            data = self._read()
            data["outfits"] = [{"id": "outfit_keep", "name": "保持原头像服装", "mode": "text",
                                "description": "保持所选头像原有的服装", "is_default": True}]
            self._write(data)

    def _ensure_default_cover_ref(self) -> None:
        """Ensure the built-in default cover style reference exists in catalog even for existing studios."""
        default_file = self.assets_dir / "cover_refs" / "cover_ref_default.jpg"
        if not default_file.exists():
            return
        data = self._read()
        refs = data.get("cover_refs", [])
        if any(it.get("id") == "cover_ref_default" for it in refs):
            return
        has_default = any(it.get("is_default") for it in refs)
        refs.append({
            "id": "cover_ref_default",
            "name": "默认爆款风格（大字金标+实物桌面+蓝红胶囊）",
            "filename": "cover_ref_default.jpg",
            "description": "顶部白边红字气泡引子 + 超大3D立体描边黄金色主标题 + 白底黑黄副标题胶囊 + 红蓝双色权威信任标签 + 下半屏明亮暖木桌面真实作品/奖杯/手绘笔记场景 + 底部深色圆角行动栏，零人物正脸",
            "is_default": not has_default,
            "created_at": int(time.time()),
        })
        data["cover_refs"] = refs
        self._write(data)

    def _read(self) -> Dict[str, List[Dict[str, Any]]]:
        if not self.catalog_path.exists():
            return {c: [] for c in VALID_CATEGORIES}
        data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
        for c in VALID_CATEGORIES:
            data.setdefault(c, [])
        return data

    def _write(self, data: Dict[str, List[Dict[str, Any]]]) -> None:
        tmp = self.catalog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.catalog_path)

    def _copy_if_exists(self, src: Path, cat: str, dst_name: str) -> Optional[str]:
        if not src.exists():
            return None
        dst = self.assets_dir / cat / dst_name
        if not dst.exists():
            shutil.copy2(src, dst)
        return dst_name

    def _ensure_seeded(self) -> None:
        if self.catalog_path.exists():
            return
        now = int(time.time())
        cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in VALID_CATEGORIES}

        # Seed existing lecturer avatars
        avatar_seeds = [
            ("avatar_denim", "浅蓝牛仔衬衫（最新）", UPLOAD_ARCHIVE_DIR / "media_1797670632039_51e3dd17.jpg", "avatar_denim.jpg", True),
            ("avatar_pink", "浅粉色衬衫", UPLOAD_ARCHIVE_DIR / "media_1797320528094_503f015c.jpg", "avatar_pink.jpg", False),
            ("avatar_green", "深墨绿衬衫", UPLOAD_ARCHIVE_DIR / "media_1797305617884_6c2c15c9.jpg", "avatar_green.jpg", False),
            ("avatar_navy", "藏蓝 POLO", UPLOAD_ARCHIVE_DIR / "media_1796885991359_d5c98943.jpg", "avatar_navy.jpg", False),
        ]
        for aid, name, src, fname, is_def in avatar_seeds:
            saved = self._copy_if_exists(src, "avatars", fname)
            if saved:
                cat["avatars"].append({
                    "id": aid,
                    "name": name,
                    "filename": saved,
                    "is_default": is_def,
                    "created_at": now,
                })

        # Seed outfit presets (supports both text prompt presets AND uploaded outfit reference images)
        cat["outfits"] = [
            {
                "id": "outfit_keep",
                "name": "保持原头像服装",
                "mode": "text",
                "description": "严格保持所选讲师头像原有的衬衫/服装款式与颜色不变",
                "filename": None,
                "is_default": True,
                "created_at": now,
            },
            {
                "id": "outfit_denim",
                "name": "浅蓝水洗牛仔衬衫",
                "mode": "text",
                "description": "浅蓝色水洗牛仔质感有领长袖衬衫，领口微开两颗白色纽扣，清爽专业产品总监风格",
                "filename": None,
                "is_default": False,
                "created_at": now,
            },
            {
                "id": "outfit_dark_blazer",
                "name": "深灰休闲西装 + 白T",
                "mode": "text",
                "description": "深炭灰色简约无垫肩休闲西装外套，内搭纯白色圆领质感T恤，稳重干练科技导师风格",
                "filename": None,
                "is_default": False,
                "created_at": now,
            },
            {
                "id": "outfit_khaki_shirt",
                "name": "卡其色棉麻休闲衬衫",
                "mode": "text",
                "description": "暖卡其米色挺括纯棉长袖衬衫，领口自然敞开一颗扣，亲切温暖不严肃",
                "filename": None,
                "is_default": False,
                "created_at": now,
            },
            {
                "id": "outfit_navy_sweater",
                "name": "藏青针织衫 + 白衬衫领",
                "mode": "text",
                "description": "深藏青色细腻圆领薄羊绒针织衫，内搭露出的洁白衬衫翻领，冬季沉稳权威感",
                "filename": None,
                "is_default": False,
                "created_at": now,
            },
        ]

        # Seed verified voice references
        v5_mid = self.workspace_root / "视频5_2035政策三力_一页笔记" / "user_voice_ref_mid5s.mp3"
        v4_mid = self.workspace_root / "视频4_轮椅旅行导览_往深里挖一步" / "成片_Seedance2.5_混合省钱版" / "user_voice_ref_mid5s.mp3"
        full_voice = self.workspace_root / "讲师本人真实音色参考.mp3"
        voice_src = v5_mid if v5_mid.exists() else v4_mid
        if self._copy_if_exists(voice_src, "voices", "voice_real_5s_clean.mp3"):
            cat["voices"].append({
                "id": "voice_real_5s",
                "name": "讲师本人 5 秒干声（已验零串词推荐）",
                "filename": "voice_real_5s_clean.mp3",
                "duration": 5.0,
                "is_default": True,
                "created_at": now,
            })
        if self._copy_if_exists(full_voice, "voices", "voice_real_13s.mp3"):
            cat["voices"].append({
                "id": "voice_real_13s",
                "name": "讲师本人 13 秒完整干声",
                "filename": "voice_real_13s.mp3",
                "duration": 13.5,
                "is_default": False,
                "created_at": now,
            })

        # Seed reusable real evidence screenshots (clean, zero old subtitles, zero alpha)
        ev_seeds = [
            (
                "ev_wheelchair_app",
                "《轻松出行导览》无障碍真机截图（净版）",
                self.workspace_root / "视频5_2035政策三力_一页笔记" / "分镜预览图_每2秒" / "25_00m48s_clean.png",
                "ev_wheelchair_app.png",
            ),
            (
                "ev_pdf_award_p5",
                "深圳教育局获奖名单第5页（已打码·保留陈华山）",
                self.workspace_root / "视频5_2035政策三力_一页笔记" / "分镜预览图_每2秒" / "26_00m50s_clean.png",
                "ev_pdf_award_p5.png",
            ),
            (
                "ev_mars_app",
                "《飞往火星2038》真机任务中心截图",
                UPLOAD_ARCHIVE_DIR / "media_1796971397213_6f46cbd6.jpg",
                "ev_mars_app.jpg",
            ),
            (
                "ev_large_text_app",
                "《语音大字导览》真机截图",
                UPLOAD_ARCHIVE_DIR / "media_1796971397210_a090ae3a.jpg",
                "ev_large_text_app.jpg",
            ),
        ]
        for eid, name, src, fname in ev_seeds:
            saved = self._copy_if_exists(src, "evidence", fname)
            if saved:
                cat["evidence"].append({
                    "id": eid,
                    "name": name,
                    "filename": saved,
                    "created_at": now,
                })

        self._write(cat)

    def list_all(self) -> Dict[str, List[Dict[str, Any]]]:
        data = self._read()
        out = {}
        for c in VALID_CATEGORIES:
            items = []
            for item in data.get(c, []):
                rec = dict(item)
                if rec.get("filename"):
                    rec["url"] = f"/api/assets/file/{c}/{rec['filename']}"
                    rec["abs_path"] = str((self.assets_dir / c / rec["filename"]).resolve())
                items.append(rec)
            out[c] = items
        return out

    def get_item(self, category: str, item_id: str) -> Optional[Dict[str, Any]]:
        for item in self.list_all().get(category, []):
            if item["id"] == item_id:
                return item
        return None

    def add_file_asset(
        self,
        category: str,
        name: str,
        orig_filename: str,
        content: bytes,
        description: str = "",
        is_default: bool = False,
    ) -> Dict[str, Any]:
        if category not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category: {category}")
        ext = Path(orig_filename).suffix.lower() or ".png"
        if ext not in ({'.mp3', '.wav', '.m4a', '.aac', '.flac', '.ogg', '.webm', '.aiff'} if category == 'voices'
                       else {'.png', '.jpg', '.jpeg', '.webp', '.heic', '.heif', '.avif', '.gif', '.bmp'}):
            raise ValueError('请上传支持的图片或音频文件')
        aid = f"{category[:-1]}_{secrets.token_hex(4)}"
        fname = f"{aid}{ext}"
        dst = self.assets_dir / category / fname
        dst.write_bytes(content)

        data = self._read()
        if is_default:
            for it in data[category]:
                it["is_default"] = False
        rec: Dict[str, Any] = {
            "id": aid,
            "name": name.strip() or orig_filename,
            "filename": fname,
            "is_default": is_default,
            "created_at": int(time.time()),
        }
        if category == "outfits":
            rec["mode"] = "image"
            rec["description"] = description.strip() or f"换装参考图：{rec['name']}"
        data[category].insert(0, rec)
        self._write(data)
        rec["url"] = f"/api/assets/file/{category}/{fname}"
        rec["abs_path"] = str(dst.resolve())
        return rec

    def add_text_outfit(self, name: str, description: str) -> Dict[str, Any]:
        data = self._read()
        aid = f"outfit_{secrets.token_hex(4)}"
        rec = {
            "id": aid,
            "name": name.strip(),
            "mode": "text",
            "description": description.strip(),
            "filename": None,
            "is_default": False,
            "created_at": int(time.time()),
        }
        data["outfits"].insert(0, rec)
        self._write(data)
        return rec

    def delete_asset(self, category: str, item_id: str) -> bool:
        if category not in VALID_CATEGORIES:
            return False
        data = self._read()
        kept = []
        removed = None
        for it in data[category]:
            if it["id"] == item_id:
                removed = it
            else:
                kept.append(it)
        if not removed:
            return False
        if removed.get("filename"):
            p = self.assets_dir / category / removed["filename"]
            if p.exists():
                p.unlink()
        data[category] = kept
        self._write(data)
        return True

    def set_default(self, category: str, item_id: str) -> bool:
        if category not in VALID_CATEGORIES:
            return False
        data = self._read()
        found = False
        for it in data[category]:
            if it["id"] == item_id:
                it["is_default"] = True
                found = True
            else:
                it["is_default"] = False
        if found:
            self._write(data)
        return found

    def resolve_file(self, category: str, filename: str) -> Path:
        if category not in VALID_CATEGORIES or "/" in filename or ".." in filename:
            raise FileNotFoundError("Invalid asset path")
        p = (self.assets_dir / category / filename).resolve()
        if p.parent != self.assets_dir / category or not p.is_file():
            raise FileNotFoundError("Asset not found")
        return p
