"""Isolated Apple Silicon worker. Reads a JSON job from stdin; never fetches models."""
import os
os.environ.update(NUMBA_DISABLE_JIT="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import json
import re
import subprocess
import sys
from pathlib import Path

import av
import mlx.core as mx
import mlx_whisper
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1] / ".local-voice"


def transcribe(samples):
    result = mlx_whisper.transcribe(samples, path_or_hf_repo=str(ROOT / "whisper-small-mlx"),
                                    language="zh", word_timestamps=True, temperature=0.0,
                                    condition_on_previous_text=False, initial_prompt="以下是简体中文普通话。")
    return [[round(w['start'], 2), round(w['end'], 2), w['word']]
            for segment in result['segments'] for w in segment.get('words', []) if w['word'].strip()]


def pcm(path, hz, *, expect_silence=False):
    buf = subprocess.check_output([FF, '-nostdin', '-loglevel', 'error', '-i', path, '-vn', '-ac', '1',
                                   '-ar', str(hz), '-f', 'f32le', '-'], timeout=120)
    a = np.frombuffer(buf, dtype='<f4').copy()
    if not a.size or not np.isfinite(a).all():
        raise ValueError('音轨为空或无效：' + Path(path).name)
    quiet = np.max(np.abs(a)) < .005
    if expect_silence and not quiet:
        raise ValueError('无口播段检测到声音，请核对音轨：' + Path(path).name)
    if not expect_silence and quiet:
        raise ValueError('音轨为静音：' + Path(path).name)
    return a


def measure(path):
    result = {}
    with av.open(str(path)) as media:
        for stream in media.streams:
            if stream.type in ('video', 'audio') and stream.duration is not None:
                result[stream.type] = round(float(stream.duration * stream.time_base), 4)
                result[stream.type + '_start'] = float((stream.start_time or 0) * stream.time_base)
    return result


def trim_mono(x, *, top_db, frame_length, hop_length):
    # Mono RMS trim without loading librosa's full JIT effects stack.
    padded = np.pad(x, frame_length // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop_length]
    power = np.mean(frames ** 2, axis=1)
    indices = np.flatnonzero(power > power.max() * 10 ** (-top_db / 10))
    if not indices.size:
        raise ValueError('参考音频无有效人声')
    a, b = indices[0] * hop_length, min(len(x), (indices[-1] + 1) * hop_length)
    return x[a:b], np.array([a, b])


def load_voice(ref):
    import librosa
    from types import SimpleNamespace
    librosa.effects = SimpleNamespace(trim=trim_mono)
    from mlx_audio.tts.utils import load_model
    from mlx_audio.codec.models.s3tokenizer import S3TokenizerV3
    samples = pcm(ref, 24000)
    if not 1 <= len(samples) / 24000 <= 30.1:
        raise ValueError('请在音色库选择 1 至 30 秒单人干声')
    transcript = ''.join(x[2] for x in transcribe(pcm(ref, 16000))).strip()
    if not transcript:
        raise ValueError('参考干声无法识别，请检查所选音色')
    model = load_model(str(ROOT / 'Fun-CosyVoice3-0.5B-2512-fp16'))
    tokenizer = S3TokenizerV3('speech_tokenizer_v3')
    tokenizer.load_weights(str(ROOT / 'S3TokenizerV3/model.safetensors'))
    tokenizer.eval()
    model._s3_tokenizer = tokenizer
    return model, mx.array(samples), 'You are a helpful assistant.<|endofprompt|>' + transcript.rstrip('。.!！') + '。'


def speak(voice, text, target, segments=None):
    model, ref, transcript = voice
    text = re.sub(r'(\d{4})[—–-](\d{4})', r'\1至\2', text)
    text = re.sub(r'\d{4}(?!\d)', lambda m: m[0].translate(str.maketrans('0123456789', '零一二三四五六七八九')), text)
    pieces = [s for s in (segments or re.split(r'(?<=[。！？；])', text)) if s.strip()]
    audio = []
    seconds = []
    for part in pieces:
        part = re.sub(r'(?<![\d.])0\.0001[%％]', '百分之零点零零，零一', part)
        part = re.sub(r'(?<![\d.])0\.(\d+)[%％]', lambda m: '百分之零点' + m[1].translate(str.maketrans('0123456789', '零一二三四五六七八九')), part)
        part = re.sub(r'(\d{4})[—–-](\d{4})', r'\1至\2', part)
        start = len(audio)
        if len(part) > 80:
            raise ValueError('单个分镜台词过长，请按画面边界拆分')
        for item in model.generate(text=part, ref_audio=ref, ref_text=transcript, stt_model=None,
                                   max_tokens=min(1200, max(100, len(part) * 18)), verbose=False):
            audio.append(np.asarray(item.audio).reshape(-1))
        duration = sum(len(x) for x in audio[start:]) / model.sample_rate
        if duration <= 0:
            raise ValueError('分镜未生成语音')
        seconds.append(duration)
    data = np.concatenate(audio)
    if not np.isfinite(data).all() or np.max(np.abs(data)) < .005:
        raise ValueError('语音合成无效')
    sf.write(target, data / max(1., np.max(np.abs(data)) / .95), model.sample_rate)
    mx.clear_cache()
    return seconds


if __name__ == '__main__':
    job = json.load(sys.stdin)
    FF = job['ffmpeg']
    voice = None
    for row in job['items']:
        path = row['source']
        meta = measure(path)
        if row.get('synthesize'):
            if voice is None:
                voice = load_voice(job['ref'])
            path = row['wav']
            mx.random.seed(row.get('seed', 42))
            meta['cue_seconds'] = speak(voice, row['text'], path, row.get('segments'))
            meta.update(measure(path))
        if row.get('silent'):
            pcm(path, 16000, expect_silence=True)
            meta['words'] = []
        elif not row.get('probe_only'):
            meta['words'] = transcribe(pcm(path, 16000))
            if not meta['words']:
                raise ValueError('音轨未检测到有效人声：' + Path(path).name)
        print('RESULT ' + json.dumps(meta, ensure_ascii=False), flush=True)
