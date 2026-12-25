#!/usr/bin/env python3
"""
ReelEngine — The Master Clock (engine/master_clock.py)

Supports dual master-clock modes:
  1. Voice-as-Clock:
     - Synthesizes narration via `gemini-api tts` (gemini-3.8-flash-tts)
     - Transcribes via `gemini-api transcribe --format json --no-speakers`
     - Refines word-level millisecond timestamps using NumPy RMS voice-activity
       envelope segmentation so every spoken word has tight start/end times
       and anchor-word lookup for visual beats & karaoke captions.
  2. Music-as-Clock:
     - Pure NumPy STFT spectral-flux onset detector + autocorrelation BPM
       estimator producing a drift-free beat grid: round(k * fps * 60 / BPM).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np


def run_cmd(cmd: list[str], cwd: str | Path | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def read_audio_mono_float(audio_path: Path, target_sr: int = 24000) -> tuple[np.ndarray, int]:
    """Load any audio file as mono float32 [-1, 1] using FFmpeg -> PCM WAV pipe."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(audio_path),
        "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg decode failed for {audio_path}: {proc.stderr.decode()}")
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    return samples, target_sr


def get_audio_duration(audio_path: Path) -> float:
    proc = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ])
    return float(proc.stdout.strip())


def synthesize_voiceover(
    text: str,
    out_wav: Path,
    voice: str = "Kore",
    style: str | None = None,
    language: str = "en-US",
    provider: str = "auto",
) -> tuple[Path, str, str | None]:
    """
    Generate 24 kHz mono WAV narration.
    Primary: `gemini-api tts` (gemini-3.8-flash-tts).
    Fallback (when provider='auto' and gemini-api auth fails, or provider='local'):
      macOS `say` (Daniel/Samantha) -> FFmpeg 24 kHz mono WAV.
    Returns: (wav_path, provider_used, warning_or_none)
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    warning: str | None = None
    if provider in ("auto", "gemini"):
        cmd = [
            "gemini-api", "tts", text,
            "--voice", voice,
            "--language", language,
            "--out", str(out_wav),
        ]
        if style:
            cmd.extend(["--style", style])
        try:
            run_cmd(cmd)
            if out_wav.exists():
                return out_wav, "gemini-api-tts", None
            alt = out_wav.with_suffix(".wav")
            if alt.exists():
                return alt, "gemini-api-tts", None
        except Exception as exc:
            if provider == "gemini":
                raise
            warning = f"gemini-api tts failed ({str(exc).splitlines()[-1] if str(exc) else exc}); fell back to local macOS TTS"

    # Local macOS TTS fallback (clean broadcast rate -> 24 kHz mono WAV)
    aiff_tmp = out_wav.with_suffix(".aiff")
    local_voice = "Daniel" if voice in ("Kore", "Puck", "Charon", "Algenib", "Fenrir") else "Samantha"
    clean_text = re.sub(r"<[^>]+>", " ", text)
    run_cmd(["say", "-v", local_voice, "-r", "188", "-o", str(aiff_tmp), clean_text])
    run_cmd([
        "ffmpeg", "-y", "-v", "error", "-i", str(aiff_tmp),
        "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(out_wav),
    ])
    aiff_tmp.unlink(missing_ok=True)
    return out_wav, f"macos-say-{local_voice}", warning


def transcribe_audio_json(audio_path: Path, out_json: Path) -> dict[str, Any] | list[Any]:
    """Run gemini-api transcribe --format json --no-speakers and parse output."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    run_cmd([
        "gemini-api", "transcribe",
        "-i", str(audio_path),
        "--format", "json",
        "--no-speakers",
        "--out", str(out_json),
    ])
    raw = out_json.read_text(encoding="utf-8").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw_text": raw}


def _parse_timestamp_to_sec(val: Any) -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return None
    s = val.strip().replace(",", ".")
    # Handle HH:MM:SS.mmm or MM:SS.mmm or 1.23s
    if s.endswith("s") and re.match(r"^\d+(\.\d+)?s$", s):
        return float(s[:-1])
    parts = s.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(s)
    except ValueError:
        return None


def _extract_segments_from_transcript(data: Any) -> list[dict[str, Any]]:
    """Normalize arbitrary JSON transcript schemas into [{text, start, end}]."""
    segments: list[dict[str, Any]] = []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("segments", "utterances", "chunks", "words", "transcript", "items", "results"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        else:
            items = [data]
    else:
        return segments

    for item in items:
        if not isinstance(item, dict):
            continue
        txt = item.get("text") or item.get("content") or item.get("word") or item.get("utterance") or item.get("transcript") or ""
        if not isinstance(txt, str) or not txt.strip():
            continue
        start = _parse_timestamp_to_sec(
            item.get("start") if "start" in item else item.get("start_time", item.get("timestamp"))
        )
        end = _parse_timestamp_to_sec(
            item.get("end") if "end" in item else item.get("end_time")
        )
        segments.append({"text": txt.strip(), "start": start, "end": end})
    return segments


def detect_speech_spans(samples: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """Detect active voiced spans (in seconds) using short-time RMS energy."""
    hop = int(sr * 0.01)  # 10 ms frames
    win = int(sr * 0.025)  # 25 ms window
    if len(samples) < win:
        return [(0.0, len(samples) / sr)]
    n_frames = 1 + (len(samples) - win) // hop
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        chunk = samples[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))

    peak = float(np.max(rms)) if len(rms) else 1.0
    thresh = max(peak * 0.06, 0.008)
    voiced = rms >= thresh

    spans: list[tuple[float, float]] = []
    in_span = False
    start_idx = 0
    for idx, v in enumerate(voiced):
        if v and not in_span:
            start_idx = idx
            in_span = True
        elif not v and in_span:
            spans.append((start_idx * 0.01, idx * 0.01))
            in_span = False
    if in_span:
        spans.append((start_idx * 0.01, n_frames * 0.01))

    # Merge tiny micro-gaps (< 120 ms) inside phrases
    merged: list[tuple[float, float]] = []
    for s, e in spans:
        if merged and (s - merged[-1][1]) < 0.12:
            merged[-1] = (merged[-1][0], e)
        elif (e - s) >= 0.04:
            merged.append((s, e))
    return merged or [(0.0, len(samples) / sr)]


def _word_weight(word: str, include_pause: bool = False) -> float:
    clean = re.sub(r"[^A-Za-z0-9]", "", word)
    vowels = len(re.findall(r"[aeiouyAEIOUY]+", clean))
    base = max(1.0, 0.55 * len(clean) + 0.8 * max(1, vowels))
    # Only add punctuation pause weight when mapping across raw wall time (never over VAD-trimmed speech)
    if include_pause:
        if word.endswith((".", "!", "?")):
            base += 2.2
        elif word.endswith((",", ";", ":", "—", "-")):
            base += 1.2
    return base


def _align_tokens_in_spans(
    tokens: list[str],
    local_spans: list[tuple[float, float]],
    start_index: int = 0,
) -> list[dict[str, Any]]:
    """Distribute `tokens` across `local_spans` using pure syllable duration (zero cumulative drift)."""
    if not tokens:
        return []
    span_durations = [max(0.03, e - s) for s, e in local_spans]
    total_voiced = sum(span_durations)
    weights = [_word_weight(w, include_pause=False) for w in tokens]
    total_weight = sum(weights)

    def voiced_pos_to_wall(v_pos: float) -> float:
        acc = 0.0
        for (s, e), d in zip(local_spans, span_durations):
            if v_pos <= acc + d + 1e-9:
                return s + max(0.0, min(d, v_pos - acc))
            acc += d
        return local_spans[-1][1]

    out: list[dict[str, Any]] = []
    cum_w = 0.0
    for offset, (w, wt) in enumerate(zip(tokens, weights)):
        v_s = (cum_w / total_weight) * total_voiced
        cum_w += wt
        v_e = (cum_w / total_weight) * total_voiced
        t_s = voiced_pos_to_wall(v_s)
        t_e = voiced_pos_to_wall(v_e)
        if t_e <= t_s:
            t_e = t_s + 0.06
        out.append({
            "index": start_index + offset,
            "word": w,
            "clean": re.sub(r"[^a-z0-9]", "", w.lower()),
            "start": round(t_s, 3),
            "end": round(t_e, 3),
        })
    return out


def align_words_to_audio(
    script_text: str,
    audio_path: Path,
    transcript_data: Any | None = None,
) -> dict[str, Any]:
    """
    Produce tight, zero-drift word timestamps directly from the TTS audio:
      1. If `gemini-api transcribe` returned per-word timestamps -> use them directly.
      2. If `gemini-api transcribe` returned timestamped sentence/phrase segments ->
         anchor EVERY segment strictly inside its own [start, end] window intersected
         with NumPy RMS active-speech spans (NO global cumulative drift!).
      3. Fallback (no transcript) -> distribute across RMS active-speech spans with
         pure syllable weight (no double-counted punctuation pause weight).
    """
    samples, sr = read_audio_mono_float(audio_path, target_sr=24000)
    duration = len(samples) / sr
    spans = detect_speech_spans(samples, sr)
    active_start = spans[0][0]
    active_end = spans[-1][1]

    # Strip inline Gemini TTS vocal tags like <short pause> from display words
    cleaned = re.sub(r"<[^>]+>", " ", script_text)
    raw_words = [w for w in cleaned.split() if w.strip()]
    if not raw_words:
        return {"duration": round(duration, 4), "active_span": [active_start, active_end], "words": []}

    segments = _extract_segments_from_transcript(transcript_data) if transcript_data else []

    # Path 1: dense per-word timestamps
    dense_words = [
        s for s in segments
        if s["start"] is not None and s["end"] is not None and len(s["text"].split()) == 1
    ]
    if len(dense_words) >= max(3, int(len(raw_words) * 0.7)):
        words_out = [
            {
                "index": i,
                "word": w["text"],
                "clean": re.sub(r"[^a-z0-9]", "", w["text"].lower()),
                "start": round(float(w["start"]), 3),
                "end": round(float(w["end"]), 3),
            }
            for i, w in enumerate(dense_words)
        ]
        return {
            "duration": round(duration, 4),
            "active_span": [round(active_start, 3), round(active_end, 3)],
            "alignment_source": "gemini_transcribe_words",
            "speech_spans": [[round(s, 3), round(e, 3)] for s, e in spans],
            "words": words_out,
        }

    # Path 2: timestamped sentence/phrase segments from gemini-api transcribe (zero cumulative drift!)
    timed_segs = [
        s for s in segments
        if s["start"] is not None and s["end"] is not None and s["end"] > s["start"]
    ]
    if timed_segs:
        words_out: list[dict[str, Any]] = []
        for seg in timed_segs:
            seg_s = max(0.0, float(seg["start"]))
            seg_e = min(duration, float(seg["end"]))
            seg_tokens = [tok for tok in seg["text"].split() if tok.strip()]
            if not seg_tokens:
                continue
            # Intersect segment bounds with RMS voiced spans to trim dead lead/trail inside the segment
            local_spans: list[tuple[float, float]] = []
            for vs, ve in spans:
                os_ = max(seg_s, vs)
                oe_ = min(seg_e, ve)
                if oe_ - os_ >= 0.04:
                    local_spans.append((os_, oe_))
            if not local_spans:
                local_spans = [(seg_s, max(seg_s + 0.08, seg_e))]
            words_out.extend(_align_tokens_in_spans(seg_tokens, local_spans, start_index=len(words_out)))

        return {
            "duration": round(duration, 4),
            "active_span": [round(active_start, 3), round(active_end, 3)],
            "alignment_source": "gemini_transcribe_segments_vad",
            "speech_spans": [[round(s, 3), round(e, 3)] for s, e in spans],
            "transcript_segments": segments,
            "words": words_out,
        }

    # Path 3: fallback (no timestamped transcript available)
    words_out = _align_tokens_in_spans(raw_words, spans, start_index=0)
    return {
        "duration": round(duration, 4),
        "active_span": [round(active_start, 3), round(active_end, 3)],
        "alignment_source": "rms_vad_syllable_aligned",
        "speech_spans": [[round(s, 3), round(e, 3)] for s, e in spans],
        "transcript_segments": segments,
        "words": words_out,
    }


def analyze_music_beats(audio_path: Path, fps: int = 30, target_duration: float | None = None) -> dict[str, Any]:
    """
    Pure NumPy STFT spectral-flux onset detector & BPM beat grid analyzer.
    Produces drift-free frame indices: frame_k = round(k * fps * 60 / bpm).
    """
    samples, sr = read_audio_mono_float(audio_path, target_sr=22050)
    duration = len(samples) / sr
    use_dur = min(duration, target_duration) if target_duration else duration

    hop = 512
    n_fft = 1024
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = max(1, 1 + (len(samples) - n_fft) // hop)

    # Compute spectral flux onset envelope
    mag_prev = np.zeros(n_fft // 2 + 1, dtype=np.float32)
    flux = np.zeros(n_frames, dtype=np.float32)
    rms_env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        frame = samples[i * hop : i * hop + n_fft]
        if len(frame) < n_fft:
            break
        rms_env[i] = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        spec = np.abs(np.fft.rfft(frame * win))
        diff = spec - mag_prev
        flux[i] = float(np.sum(np.maximum(diff, 0.0)))
        mag_prev = spec

    # Normalize flux
    flux_max = float(np.max(flux)) if len(flux) else 1.0
    flux_norm = flux / (flux_max + 1e-9)
    frame_rate = sr / hop

    # Estimate BPM via autocorrelation in [85, 165] BPM range
    f_centered = flux_norm - np.mean(flux_norm)
    ac = np.correlate(f_centered, f_centered, mode="full")[len(f_centered) - 1 :]
    min_lag = max(1, int(frame_rate * 60.0 / 165.0))
    max_lag = min(len(ac) - 1, int(frame_rate * 60.0 / 85.0))
    if max_lag > min_lag:
        best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
        bpm = round(float(frame_rate * 60.0 / best_lag), 2)
    else:
        bpm = 120.0

    # Find strongest bar entry (skip quiet intro if RMS is low in first 2s)
    window_frames = max(1, int(frame_rate * 1.5))
    if len(rms_env) > window_frames * 2:
        kernel = np.ones(window_frames, dtype=np.float32) / window_frames
        smooth_rms = np.convolve(rms_env, kernel, mode="valid")
        peak_rms = float(np.max(smooth_rms))
        strong_indices = np.where(smooth_rms >= peak_rms * 0.65)[0]
        # Keep entry offset so at least `use_dur` remains
        max_start_idx = max(0, int((duration - use_dur) * frame_rate))
        valid_strong = strong_indices[strong_indices <= max_start_idx]
        strongest_entry_sec = round(float(valid_strong[0] / frame_rate), 3) if len(valid_strong) else 0.0
    else:
        strongest_entry_sec = 0.0

    # Detect sharp onset peaks
    onsets: list[dict[str, float]] = []
    min_sep = max(1, int(frame_rate * 0.12))
    last_peak = -min_sep
    for i in range(1, len(flux_norm) - 1):
        if flux_norm[i] > 0.35 and flux_norm[i] >= flux_norm[i - 1] and flux_norm[i] >= flux_norm[i + 1]:
            if i - last_peak >= min_sep:
                t = i / frame_rate
                if t <= use_dur:
                    onsets.append({"time": round(t, 3), "strength": round(float(flux_norm[i]), 3)})
                    last_peak = i

    # Drift-free beat grid: frame_k = round(k * fps * 60 / bpm)
    beat_sec = 60.0 / bpm
    n_beats = int(math.floor(use_dur / beat_sec)) + 1
    beats = []
    for k in range(n_beats):
        frame_idx = int(round(k * fps * 60.0 / bpm))
        t_sec = round(frame_idx / fps, 4)
        if t_sec <= use_dur + 1e-6:
            beats.append({
                "index": k,
                "bar": (k // 4) + 1,
                "beat_in_bar": (k % 4) + 1,
                "is_downbeat": (k % 4) == 0,
                "frame": frame_idx,
                "time": t_sec,
            })

    # Per-frame audio energy curve (for reactive visualizers in stage.html)
    total_video_frames = int(round(use_dur * fps))
    energy_curve = []
    for f in range(total_video_frames):
        t_f = f / fps + strongest_entry_sec
        idx = min(len(rms_env) - 1, max(0, int(t_f * frame_rate)))
        val = float(rms_env[idx] / (float(np.max(rms_env)) + 1e-9))
        energy_curve.append(round(val, 3))

    return {
        "duration": round(duration, 4),
        "bpm": bpm,
        "fps": fps,
        "strongest_entry_sec": strongest_entry_sec,
        "beats": beats,
        "onsets": onsets[:64],
        "energy_curve": energy_curve,
    }


def build_caption_groups(
    words: list[dict[str, Any]],
    max_words: int = 3,
    max_gap_sec: float = 0.32,
) -> list[dict[str, Any]]:
    """Group word timestamps into punchy 2-3 word TikTok/Reels kinetic caption chunks, breaking on pauses."""
    groups: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []
    for idx, w in enumerate(words):
        buf.append(w)
        ends_clause = w["word"].endswith((".", "!", "?", ",", ":", ";", "—"))
        next_gap = (words[idx + 1]["start"] - w["end"]) if idx + 1 < len(words) else 0.0
        if len(buf) >= max_words or ends_clause or next_gap > max_gap_sec:
            groups.append({
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "text": " ".join(x["word"] for x in buf),
                "words": buf,
            })
            buf = []
    if buf:
        groups.append({
            "start": buf[0]["start"],
            "end": buf[-1]["end"],
            "text": " ".join(x["word"] for x in buf),
            "words": buf,
        })
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description="ReelEngine Master Clock (Voice & Music)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_voice = sub.add_parser("voice", help="Generate TTS voiceover and build word-level clock JSON")
    p_voice.add_argument("--text", required=True, help="Verbatim narration script")
    p_voice.add_argument("--out-wav", required=True, help="Output WAV path")
    p_voice.add_argument("--out-clock", required=True, help="Output clock JSON path")
    p_voice.add_argument("--voice", default="Kore", help="Gemini TTS voice (Kore, Puck, Charon, Algenib...)")
    p_voice.add_argument("--style", default=None, help="Delivery style direction")
    p_voice.add_argument("--skip-tts", action="store_true", help="Reuse existing --out-wav")
    p_voice.add_argument("--skip-transcribe", action="store_true", help="Skip gemini-api transcribe call")

    p_music = sub.add_parser("music", help="Analyze BPM, downbeats, onsets, and energy curve of music")
    p_music.add_argument("--audio", required=True, help="Input audio file")
    p_music.add_argument("--out-clock", required=True, help="Output music clock JSON path")
    p_music.add_argument("--fps", type=int, default=30)
    p_music.add_argument("--duration", type=float, default=None)

    args = parser.parse_args()
    if args.cmd == "voice":
        wav_path = Path(args.out_wav)
        if not args.skip_tts:
            wav_path, _, _ = synthesize_voiceover(args.text, wav_path, voice=args.voice, style=args.style)
        transcript_data = None
        if not args.skip_transcribe:
            t_path = wav_path.with_suffix(".transcript.json")
            try:
                transcript_data = transcribe_audio_json(wav_path, t_path)
            except Exception as exc:
                transcript_data = {"warning": f"transcribe skipped: {exc}"}
        aligned = align_words_to_audio(args.text, wav_path, transcript_data)
        aligned["audio_path"] = str(wav_path)
        aligned["caption_groups"] = build_caption_groups(aligned["words"], max_words=3)
        out_path = Path(args.out_clock)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(aligned, indent=2), encoding="utf-8")
        print(json.dumps({"status": "ok", "wav": str(wav_path), "clock": str(out_path), "duration": aligned["duration"], "word_count": len(aligned["words"])}))
    elif args.cmd == "music":
        info = analyze_music_beats(Path(args.audio), fps=args.fps, target_duration=args.duration)
        out_path = Path(args.out_clock)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps({"status": "ok", "clock": str(out_path), "bpm": info["bpm"], "beats": len(info["beats"]), "strongest_entry_sec": info["strongest_entry_sec"]}))


if __name__ == "__main__":
    main()
