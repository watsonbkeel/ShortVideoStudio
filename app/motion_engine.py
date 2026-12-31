import asyncio
import json
import math
import re
import shutil
import zipfile
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image


def compute_hybrid_blocks(
    frames: List[Dict[str, Any]],
    frame_modes: Dict[str, str],
    sec_per_frame: float = 2.0,
    job_price: float = 6.0,
    sec_price: float = 0.32,
    block_durations: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Group consecutive storyboard frames into numbered talking / motion blocks and compute optimal cost."""
    blocks: List[Dict[str, Any]] = []
    for fr in frames:
        fn = fr["filename"]
        mode = frame_modes.get(fn, "motion")
        if mode not in ("talking", "motion"):
            mode = "motion"
        if not blocks or blocks[-1]["mode"] != mode:
            blocks.append({
                "block_index": len(blocks) + 1,
                "mode": mode,
                "frames": [fr],
            })
        else:
            blocks[-1]["frames"].append(fr)

    total_talking_sec = 0.0
    total_motion_sec = 0.0
    talking_block_count = 0

    for b in blocks:
        dur = round(len(b["frames"]) * sec_per_frame, 1)
        # A plan can pin a specific span without shifting subsequent blocks after edits.
        span = b['mode'] + ':' + b['frames'][0]['filename'] + ':' + b['frames'][-1]['filename']
        locked = (block_durations or {}).get(span)
        if isinstance(locked, (int, float)) and len(b['frames']) * .5 <= locked <= len(b['frames']) * 30:
            dur = float(locked)
            b['duration_locked'] = True
        b["duration_sec"] = dur
        b["frame_count"] = len(b["frames"])
        b["start_label"] = b["frames"][0]["time_label"]
        b["end_label"] = b["frames"][-1]["time_label"]
        idx_str = f"{b['block_index']:02d}"
        if b["mode"] == "talking":
            talking_block_count += 1
            total_talking_sec += dur
            b["label"] = f"{idx_str}_真人口播_{int(round(dur))}s"
            b["output_filename"] = f"{idx_str}_真人口播_{int(round(dur))}s.mp4"
        else:
            total_motion_sec += dur
            b["label"] = f"{idx_str}_代码动效720P_{int(round(dur))}s"
            b["output_filename"] = f"{idx_str}_代码动效720P_{int(round(dur))}s.mp4"

    # Add 0.5s clean pause gap between multiple talking blocks packed into 1 AI call
    packed_talking_sec = 0
    if total_talking_sec > 0:
        gaps = max(0, talking_block_count - 1) * 0.5
        packed_talking_sec = max(5, min(30, int(round(total_talking_sec + gaps))))

    # Lowest cost model choice for packed talking clip
    if packed_talking_sec == 0:
        rec_model = "none"
        est_cost = 0.0
    elif packed_talking_sec <= 18:
        rec_model = "seedance-2.5-sec-a"
        est_cost = round(packed_talking_sec * sec_price, 2)
    else:
        rec_model = "seedance-2.5-job-w"
        est_cost = round(job_price, 2)

    return {
        "blocks": blocks,
        "talking_frames": sum(b["frame_count"] for b in blocks if b["mode"] == "talking"),
        "motion_frames": sum(b["frame_count"] for b in blocks if b["mode"] == "motion"),
        "talking_blocks": talking_block_count,
        "total_talking_sec": round(total_talking_sec, 1),
        "packed_talking_sec": packed_talking_sec,
        "total_motion_sec": round(total_motion_sec, 1),
        "recommended_model": rec_model,
        "estimated_ai_cost": est_cost,
        "resolution": "720x1280 @ 24fps (对齐 Seedance 720P)",
    }


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _cosine_ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _load_9_16_rgb(path: Path, target_w: int = 1152, target_h: int = 2048) -> Image.Image:
    im = Image.open(path).convert("RGB")
    # Preserve native 720x1280 frames without pointless upscale/downscale (faster + sharper!)
    if im.size in ((720, 1280), (target_w, target_h)):
        return im
    tw_ratio = target_w / target_h
    iw, ih = im.size
    if abs((iw / ih) - tw_ratio) < 0.01 and iw >= 720:
        return im
    if iw / ih > tw_ratio:
        new_w = int(round(ih * tw_ratio))
        x0 = (iw - new_w) // 2
        im = im.crop((x0, 0, x0 + new_w, ih))
    else:
        new_h = int(round(iw / tw_ratio))
        y0 = (ih - new_h) // 2
        im = im.crop((0, y0, iw, y0 + new_h))
    out_size = (720, 1280) if im.size[0] <= 800 else (target_w, target_h)
    im = im.resize(out_size, Image.Resampling.LANCZOS)
    return im


def _are_frames_aligned(im_a: Image.Image, im_b: Image.Image) -> bool:
    """Detect pixel-locked progressive frames (e.g. 03->04->05 cards lighting up on same background)."""
    ta = im_a.resize((48, 85), Image.Resampling.BILINEAR).tobytes()
    tb = im_b.resize((48, 85), Image.Resampling.BILINEAR).tobytes()
    diff = sum(abs(a - b) for a, b in zip(ta, tb)) / len(ta)
    return diff < 28.0


def _sample_subpixel_720p(
    im: Image.Image,
    zoom: float = 1.0,
    shift_x_px: float = 0.0,
    shift_y_px: float = 0.0,
    out_w: int = 720,
    out_h: int = 1280,
) -> Image.Image:
    """True float64 subpixel bicubic sampling (ZERO integer-pixel rounding jitter!)."""
    src_w, src_h = im.size
    if abs(zoom - 1.0) < 1e-6 and abs(shift_x_px) < 1e-6 and abs(shift_y_px) < 1e-6:
        return im.resize((out_w, out_h), Image.Resampling.LANCZOS)
    s = (src_w / float(out_w)) / float(zoom)
    tx = (src_w - out_w * s) * 0.5 - shift_x_px * s
    ty = (src_h - out_h * s) * 0.5 - shift_y_px * s
    return im.transform(
        (out_w, out_h),
        Image.Transform.AFFINE,
        (s, 0.0, tx, 0.0, s, ty),
        resample=Image.Resampling.BICUBIC,
    )


def _render_motion_sync(
    ffmpeg_bin: str,
    frame_paths: List[Path],
    output_mp4: Path,
    sec_per_frame: float,
    motion_style: str,
    fade_sec: float,
) -> None:
    import subprocess

    fps = 24
    out_w, out_h = 720, 1280
    n = len(frame_paths)
    images = [_load_9_16_rgb(fp) for fp in frame_paths]
    aligned_next = [
        _are_frames_aligned(images[i], images[i + 1]) if i + 1 < n else False
        for i in range(n)
    ]

    # Group consecutive pixel-locked frames so their zoom flows smoothly as ONE continuous motion
    group_id = [0] * n
    gid = 0
    for i in range(1, n):
        if not aligned_next[i - 1]:
            gid += 1
        group_id[i] = gid

    # Compute exact timeline per frame (total duration = n * sec_per_frame)
    frames_per_slide = max(12, int(round(sec_per_frame * fps)))
    total_frames = n * frames_per_slide
    total_sec = total_frames / float(fps)
    trans_frames = max(6, min(frames_per_slide // 2, int(round(fade_sec * fps)))) if n > 1 else 0

    # Pre-compute group span in global frame indices for continuous zero-reset drift
    group_spans: Dict[int, Tuple[int, int]] = {}
    for i in range(n):
        g = group_id[i]
        s_idx = i * frames_per_slide
        e_idx = (i + 1) * frames_per_slide
        if g not in group_spans:
            group_spans[g] = (s_idx, e_idx)
        else:
            group_spans[g] = (group_spans[g][0], e_idx)

    # Pre-cache static 720p images for steady_dissolve mode (blazing fast!)
    static_720 = (
        [im.resize((out_w, out_h), Image.Resampling.LANCZOS) for im in images]
        if motion_style == "steady_dissolve"
        else None
    )

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin, "-hide_banner", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", str(fps),
        "-i", "pipe:0",
        "-f", "lavfi", "-t", f"{total_sec:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
        "-map", "0:v:0", "-map", "1:a:0", "-shortest",
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(fps),
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
        "-movflags", "+faststart", "-f", "mp4",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    def render_slide_at(slide_i: int, global_f: int, slide_offset_px: float = 0.0) -> Image.Image:
        if motion_style == "steady_dissolve":
            assert static_720 is not None
            return static_720[slide_i]
        g_start, g_end = group_spans[group_id[slide_i]]
        g_len = max(1, g_end - g_start)
        u = max(0.0, min(1.0, (global_f - g_start) / float(g_len)))
        # Ultra-gentle unidirectional subpixel push-in (1.000 -> 1.028), NEVER reverses!
        zoom = 1.0 + 0.028 * _cosine_ease(u)
        return _sample_subpixel_720p(images[slide_i], zoom=zoom, shift_x_px=slide_offset_px, out_w=out_w, out_h=out_h)

    try:
        for gf in range(total_frames):
            slide_i = min(n - 1, gf // frames_per_slide)
            local_f = gf - slide_i * frames_per_slide

            # Check if we are in the smooth transition zone at the end of slide_i -> slide_i + 1
            if slide_i < n - 1 and trans_frames > 0 and local_f >= frames_per_slide - trans_frames:
                t_raw = (local_f - (frames_per_slide - trans_frames)) / float(trans_frames)
                alpha = _smoothstep(t_raw)
                is_aligned = aligned_next[slide_i]

                if motion_style == "gentle_slide" and not is_aligned:
                    # Subtle glide-in (36px) + smooth opacity dissolve, zero harsh jump
                    out_im = render_slide_at(slide_i, gf, slide_offset_px=-24.0 * alpha)
                    in_im = render_slide_at(slide_i + 1, gf, slide_offset_px=36.0 * (1.0 - alpha))
                    frame_im = Image.blend(out_im, in_im, alpha)
                else:
                    # Silky zero-jitter cross-dissolve (and pixel-locked glow-ignition for aligned cards!)
                    out_im = render_slide_at(slide_i, gf)
                    in_im = render_slide_at(slide_i + 1, gf)
                    frame_im = Image.blend(out_im, in_im, alpha)
            else:
                frame_im = render_slide_at(slide_i, gf)

            proc.stdin.write(frame_im.tobytes())
        proc.stdin.close()
        proc.stdin = None
        _, err_b = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"720P 无抖动渲染编码失败：{err_b.decode('utf-8', errors='replace')[-300:]}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise


async def render_motion_block_720p(
    ffmpeg_bin: str,
    frame_paths: List[Path],
    output_mp4: Path,
    sec_per_frame: float = 2.0,
    fade_sec: float = 0.40,
    motion_style: str = "smooth_push",
    log_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    Render a list of 9:16 storyboard PNGs into a butter-smooth, ZERO-JITTER 720x1280 @ 24fps MP4
    using float64 subpixel bicubic sampling + smoothstep cross-dissolve (matching Seedance 720P 1:1).
    motion_style:
      - 'smooth_push': 柔和单向亚像素微推 + 丝滑叠化（像素对齐卡片自动锁机位渐进点亮，默认推荐）
      - 'steady_dissolve': 稳态零缩放 + 纯丝滑叠化（PPT 级零晃动，文字极致锐利）
      - 'gentle_slide': 轻盈缓滑切页 + 柔和淡入
    """
    if not frame_paths:
        raise ValueError("No frames to render")

    style_cn = {
        "smooth_push": "亚像素无抖动微推 + 丝滑叠化",
        "steady_dissolve": "稳态零缩放 + 纯丝滑叠化",
        "gentle_slide": "轻盈缓滑切页 + 丝滑淡入",
    }.get(motion_style, motion_style)
    if log_cb:
        log_cb(f"采用【{style_cn}】引擎渲染 {len(frame_paths)} 帧 → {output_mp4.name} (720×1280 @ 24fps)")

    # Keep the last complete MP4 readable until FFmpeg finishes writing the new one.
    pending = output_mp4.with_name('.render-' + uuid.uuid4().hex + '.partial')
    await asyncio.to_thread(
        _render_motion_sync,
        ffmpeg_bin,
        frame_paths,
        pending,
        sec_per_frame,
        motion_style,
        fade_sec,
    )
    pending.replace(output_mp4)
    return output_mp4


async def split_packed_talking_video(
    ffmpeg_bin: str,
    packed_mp4: Path,
    talking_blocks: List[Dict[str, Any]],
    out_dir: Path,
    log_cb: Optional[Callable[[str], None]] = None,
) -> List[Path]:
    """Split a single packed talking-head video into numbered per-block clips using silence/scene boundaries."""
    if not packed_mp4.exists() or not talking_blocks:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe exact duration and silence midpoints
    p = await asyncio.create_subprocess_exec(
        ffmpeg_bin, "-hide_banner", "-i", str(packed_mp4),
        "-af", "silencedetect=n=-32dB:d=0.25", "-f", "null", "-",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    out_b, _ = await p.communicate()
    txt = out_b.decode("utf-8", errors="replace")

    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
    total_dur = (
        int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
        if m_dur else sum(b["duration_sec"] for b in talking_blocks)
    )

    silences: List[float] = []
    starts = [float(x) for x in re.findall(r"silence_start:\s*(\d+(?:\.\d+)?)", txt)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*(\d+(?:\.\d+)?)", txt)]
    for s, e in zip(starts, ends):
        silences.append((s + e) / 2.0)

    # Compute target split points proportionally and snap to nearest detected silence within +-1.8s
    k = len(talking_blocks)
    weights = [b["duration_sec"] for b in talking_blocks]
    sum_w = sum(weights) or 1.0
    cuts = [0.0]
    acc = 0.0
    for i in range(k - 1):
        acc += weights[i]
        target_t = total_dur * (acc / sum_w)
        best_t = target_t
        best_diff = 1.8
        for st in silences:
            if abs(st - target_t) < best_diff and st > cuts[-1] + 1.0 and st < total_dur - 1.0:
                best_diff = abs(st - target_t)
                best_t = st
        cuts.append(round(best_t, 3))
    cuts.append(round(total_dur, 3))

    results: List[Path] = []
    for i, b in enumerate(talking_blocks):
        t0, t1 = cuts[i], cuts[i + 1]
        dst = out_dir / b["output_filename"]
        if log_cb:
            log_cb(f"切分口播段 {dst.name} ({t0:.2f}s → {t1:.2f}s)")
        pc = await asyncio.create_subprocess_exec(
            ffmpeg_bin, "-hide_banner", "-y",
            "-i", str(packed_mp4),
            "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}",
            "-vf", "scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p",
            "-c:v", "libx264", "-crf", "17", "-preset", "fast",
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
            "-movflags", "+faststart",
            str(dst),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        await pc.communicate()
        if pc.returncode == 0 and dst.exists():
            results.append(dst)
    return results


async def mux_custom_audio_onto_clip(
    ffmpeg_bin: str,
    video_mp4: Path,
    audio_file: Path,
    output_mp4: Path,
) -> Path:
    """Replace silent audio on a 720P motion clip with user's self-recorded audio (auto-normalized to -16.2dB)."""
    p_vol = await asyncio.create_subprocess_exec(
        ffmpeg_bin, "-hide_banner", "-i", str(audio_file), "-af", "volumedetect", "-f", "null", "-",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    out_v, _ = await p_vol.communicate()
    m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", out_v.decode("utf-8", errors="replace"))
    mean_db = float(m.group(1)) if m else -16.5
    gain_db = max(-6.0, min(10.0, round(-16.2 - mean_db, 1)))

    tmp_out = output_mp4.with_suffix(".mux_tmp.mp4")
    p = await asyncio.create_subprocess_exec(
        ffmpeg_bin, "-hide_banner", "-y",
        "-i", str(video_mp4), "-i", str(audio_file),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-af", f"volume={gain_db:+.1f}dB,alimiter=limit=0.95",
        "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(tmp_out),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    await p.communicate()
    if p.returncode != 0:
        raise RuntimeError("自录音频混流失败")
    tmp_out.replace(output_mp4)
    return output_mp4


async def prepend_cover_frame(
    ffmpeg_bin: str,
    cover_path: Path,
    video_path: Path,
    output_path: Path,
    duration: float = 2.0,
) -> Path:
    """Prepend the selected cover as a short first-frame segment without altering source video."""
    if not cover_path.is_file():
        raise FileNotFoundError('主封面文件不存在：%s' % cover_path)
    if not video_path.is_file():
        raise FileNotFoundError('待加封面的成片不存在：%s' % video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cover_clip = output_path.with_name('.cover-' + uuid.uuid4().hex + '.mp4')
    concat_file = output_path.with_name('.cover-concat-' + uuid.uuid4().hex + '.txt')
    try:
        p_cover = await asyncio.create_subprocess_exec(
            ffmpeg_bin, '-hide_banner', '-y', '-loop', '1', '-i', str(cover_path),
            '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-t', str(duration),
            '-vf', 'scale=720:1280:force_original_aspect_ratio=decrease,pad=720:1280:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p',
            '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264', '-crf', '17', '-preset', 'fast',
            '-c:a', 'aac', '-ar', '48000', '-ac', '2', '-b:a', '192k', '-movflags', '+faststart', str(cover_clip),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await p_cover.communicate()
        if p_cover.returncode != 0 or not cover_clip.is_file():
            raise RuntimeError('封面首帧视频生成失败：' + out.decode(errors='replace')[-500:])
        # Use absolute POSIX paths and escape single quotes for ffmpeg concat syntax.
        def _concat_path(p):
            return str(p.resolve()).replace("'", "'\\''")
        concat_file.write_text("file '%s'\nfile '%s'\n" % (_concat_path(cover_clip), _concat_path(video_path)), encoding='utf-8')
        p_join = await asyncio.create_subprocess_exec(
            ffmpeg_bin, '-hide_banner', '-y', '-f', 'concat', '-safe', '0', '-i', str(concat_file),
            '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-ar', '48000', '-ac', '2', '-b:a', '192k', '-movflags', '+faststart', str(output_path),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await p_join.communicate()
        if p_join.returncode != 0 or not output_path.is_file():
            raise RuntimeError('封面首帧合并失败：' + out.decode(errors='replace')[-500:])
        return output_path
    finally:
        cover_clip.unlink(missing_ok=True)
        concat_file.unlink(missing_ok=True)


def build_jianying_bundle(
    project_dir: Path,
    project_meta: Dict[str, Any],
    hybrid_info: Dict[str, Any],
    selected_cover_path: Optional[Path] = None,
) -> Path:
    """Package ordered 720P clips + uncut packed talking video + main cover + voiceover teleprompter into a Jianying ZIP."""
    hdir = project_dir / "混合省钱素材"
    hdir.mkdir(parents=True, exist_ok=True)
    zip_path = hdir / f"剪映素材包_{project_dir.name}.zip"

    # Write teleprompter & timeline guide
    guide_lines = [
        f"=== 剪映快速剪辑指南 · {project_meta.get('title', project_dir.name)} ===",
        "统一视频规格：720×1280 @ 24fps (与 Seedance 2.5 720P 完全一致，在剪映导出时一键选 1080P 即可)",
        "",
        "【主轨道按序号拖入顺序】",
    ]
    for b in hybrid_info["blocks"]:
        kind = '真人口播' if b['mode'] == 'talking' else ('代码动效（已配音及校时）' if b.get('dubbed_path') else '代码动效（原始音轨）')
        if b.get('silent'):
            kind = '代码动效（无口播）'
        guide_lines.append(
            f"  {b['output_filename']}  |  {kind}  |  约 {b['duration_sec']}s（原分镜 {b['start_label']}–{b['end_label']}，共 {b['frame_count']} 帧）"
        )
    guide_lines.extend([
        "",
        "【完整口播稿参考（对照动效段录制干声）】",
        project_meta.get("script") or "（见项目 视频拍摄与分镜方案.md）",
        "",
        "【三平台发布文案速查】",
    ])
    pubs = (project_meta.get("publish") or {}).get("platforms") or {}
    for pk, label in (("xiaohongshu", "小红书号"), ("wechat_channels", "微信视频号"), ("douyin", "抖音号")):
        pv = pubs.get(pk) or {}
        if pv.get("title") or pv.get("body"):
            guide_lines.append(f"\n--- {label} ---")
            if pv.get("title"):
                guide_lines.append(f"标题：{pv['title']}")
            if pv.get("body"):
                guide_lines.append(f"正文：\n{pv['body']}")
            if pv.get("tags"):
                guide_lines.append(f"标签：{pv['tags']}")
            if pv.get("pinned_comment"):
                guide_lines.append(f"置顶评论：{pv['pinned_comment']}")

    guide_txt = hdir / "剪映导入与配音提词稿.txt"
    guide_txt.write_text("\n".join(guide_lines), encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(guide_txt, arcname=guide_txt.name)
        for block in hybrid_info['blocks']:
            mp4 = hdir / block['output_filename']
            if mp4.is_file():
                zf.write(block.get('dubbed_path') or mp4, arcname=mp4.name)
        if selected_cover_path and selected_cover_path.exists():
            zf.write(selected_cover_path, arcname=f"99_主封面_{selected_cover_path.name}")

    return zip_path
