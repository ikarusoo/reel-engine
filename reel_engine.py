#!/usr/bin/env python3
"""
ReelEngine — Unified CLI Orchestrator (reel_engine.py)

Wires all 5 AI Motion-Reels engine pillars together from a single `project.json`:
  1. Master Clock        (`engine/master_clock.py`)  — Gemini TTS + word alignment + BPM/energy
  2. Graphics & 2.5D     (`engine/graphics_25d.py`)  — Gemini plates + RGBA chroma cutout + depth map
  3. Audio & SFX Master  (`engine/audio_master.py`)  — Lyria music + rotated transient-aligned SFX + -14 LUFS ducking
  4. Motion Choreography (`renderer/stage.html` + `motion_choreography.js`) — Closed-form springs + 2.5D camera rig
  5. Deterministic Render (`renderer/cdp_render.mjs`) — Headless Chrome CDP + 180° multi-sample shutter blur -> MP4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ENGINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE_ROOT / "engine"))

from audio_master import (
    audit_audio_loudness,
    generate_music_bed,
    master_audio_mix,
    synthesize_sfx_pack,
)
from graphics_25d import build_25d_asset_pack
from master_clock import (
    align_words_to_audio,
    analyze_music_beats,
    build_caption_groups,
    run_cmd,
    synthesize_voiceover,
    transcribe_audio_json,
)


def audit_video(mp4_path: Path) -> dict[str, Any]:
    """Verify video dimensions, frame count, fps, duration, codecs, and audio LUFS."""
    proc = run_cmd([
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json",
        str(mp4_path),
    ])
    probe = json.loads(proc.stdout)
    v_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    loudness = audit_audio_loudness(mp4_path)
    return {
        "file": str(mp4_path),
        "size_bytes": mp4_path.stat().st_size if mp4_path.exists() else 0,
        "duration_sec": round(float(probe.get("format", {}).get("duration", 0)), 3),
        "video": {
            "codec": v_stream.get("codec_name"),
            "width": v_stream.get("width"),
            "height": v_stream.get("height"),
            "r_frame_rate": v_stream.get("r_frame_rate"),
            "nb_frames": v_stream.get("nb_frames"),
            "pix_fmt": v_stream.get("pix_fmt"),
        },
        "audio": {
            "codec": a_stream.get("codec_name"),
            "sample_rate": a_stream.get("sample_rate"),
            "channels": a_stream.get("channels"),
        },
        "loudness": loudness,
    }


SUPPORTED_FORMATS = {
    ("portrait", "1080p"): {"width": 1080, "height": 1920, "logical_w": 1080, "logical_h": 1920, "aspect_ratio": "9:16", "dpr": 1},
    ("portrait", "4k"): {"width": 2160, "height": 3840, "logical_w": 1080, "logical_h": 1920, "aspect_ratio": "9:16", "dpr": 2},
    ("landscape", "1080p"): {"width": 1920, "height": 1080, "logical_w": 1920, "logical_h": 1080, "aspect_ratio": "16:9", "dpr": 1},
    ("landscape", "4k"): {"width": 3840, "height": 2160, "logical_w": 1920, "logical_h": 1080, "aspect_ratio": "16:9", "dpr": 2},
}


def resolve_video_format(orientation: str = "portrait", resolution: str = "1080p") -> dict[str, Any]:
    ori = orientation.strip().lower()
    res = resolution.strip().lower()
    if ori not in ("portrait", "landscape"):
        raise ValueError(f"Unsupported orientation '{orientation}'. Choose 'portrait' or 'landscape'.")
    if res not in ("1080p", "4k"):
        raise ValueError(f"Unsupported resolution '{resolution}'. ReelEngine always renders in '1080p' or '4k'.")
    return {"orientation": ori, "resolution": res, **SUPPORTED_FORMATS[(ori, res)]}


def build_project(
    project_json: Path,
    skip_existing_media: bool = False,
    orientation: str | None = None,
    resolution: str | None = None,
    engine_mode: str | None = None,
) -> dict[str, Any]:
    """Execute all engine pillars (2.5D or 3D WebGL) and output a verified 1080p or 4K MP4."""
    spec = json.loads(project_json.read_text(encoding="utf-8"))
    proj_dir = project_json.resolve().parent
    assets_dir = proj_dir / "assets"
    sfx_dir = assets_dir / "sfx"
    out_dir = proj_dir / "out"
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt = resolve_video_format(
        orientation=orientation or spec.get("orientation", "portrait"),
        resolution=resolution or spec.get("resolution", "1080p"),
    )
    mode = (engine_mode or spec.get("engine", "25d")).strip().lower()
    if mode not in ("25d", "3d"):
        raise ValueError(f"Unsupported engine '{mode}'. Choose '25d' or '3d'.")
    fps = int(spec.get("fps", 30))
    width = fmt["width"]
    height = fmt["height"]
    target_duration = float(spec.get("duration", 10.0))
    shutter_angle = float(spec.get("shutter_angle", 180))
    shutter_samples = int(spec.get("shutter_samples", 3))

    provider = spec.get("provider", "auto")
    providers_used: dict[str, str] = {}
    warnings: list[str] = []

    # 1. MASTER CLOCK — Voiceover via Gemini TTS (or local fallback) + Transcribe + RMS Alignment
    voice_cfg = spec.get("voice", {})
    voice_wav = assets_dir / "voiceover.wav"
    if not (skip_existing_media and voice_wav.exists()):
        voice_wav, v_prov, v_warn = synthesize_voiceover(
            text=voice_cfg["text"],
            out_wav=voice_wav,
            voice=voice_cfg.get("name", "Kore"),
            style=voice_cfg.get("style"),
            language=voice_cfg.get("language", "en-US"),
            provider=provider,
        )
        providers_used["voice"] = v_prov
        if v_warn:
            warnings.append(v_warn)
    else:
        providers_used["voice"] = "cached"

    transcript_json = assets_dir / "voiceover.transcript.json"
    transcript_data = None
    if provider != "local" and not (skip_existing_media and transcript_json.exists()):
        try:
            transcript_data = transcribe_audio_json(voice_wav, transcript_json)
            providers_used["transcribe"] = "gemini-api-transcribe"
        except Exception as exc:
            transcript_data = {"warning": str(exc)}
            providers_used["transcribe"] = "rms_vad_fallback"
    elif transcript_json.exists():
        try:
            transcript_data = json.loads(transcript_json.read_text(encoding="utf-8"))
        except Exception:
            transcript_data = None

    voice_clock = align_words_to_audio(voice_cfg["text"], voice_wav, transcript_data)
    voice_delay = float(voice_cfg.get("delay_sec", 0.25))
    # Shift word timestamps by voice_delay so captions align to wall timeline
    for w in voice_clock["words"]:
        w["start"] = round(w["start"] + voice_delay, 3)
        w["end"] = round(w["end"] + voice_delay, 3)
    voice_clock["caption_groups"] = build_caption_groups(voice_clock["words"], max_words=3)
    (proj_dir / "voice_clock.json").write_text(json.dumps(voice_clock, indent=2), encoding="utf-8")

    # 2. GRAPHICS & 2.5D — Background plate + RGBA chroma cutout + depth map
    gfx_cfg = spec.get("graphics_25d", {})
    gfx_manifest = build_25d_asset_pack(
        bg_prompt=gfx_cfg["bg_prompt"],
        subject_prompt=gfx_cfg["subject_prompt"],
        out_dir=assets_dir / "25d",
        aspect_ratio=fmt["aspect_ratio"],
        image_size="2K" if fmt["resolution"] == "4k" else gfx_cfg.get("image_size", "1K"),
        skip_existing=skip_existing_media or bool(gfx_cfg.get("use_existing_files")),
        provider=provider,
        orientation=fmt["orientation"],
    )
    providers_used["graphics_25d"] = gfx_manifest.get("provider_used", "unknown")
    if gfx_manifest.get("warning"):
        warnings.append(gfx_manifest["warning"])

    # 3. MUSIC BED (Lyria via gemini-api music or DSP fallback) + MUSIC CLOCK (BPM & Energy Curve)
    music_cfg = spec.get("music", {})
    music_file: Path | None = None
    music_clock: dict[str, Any] = {"bpm": 124.0, "strongest_entry_sec": 0.0, "beats": [], "energy_curve": []}
    if music_cfg.get("prompt"):
        existing_music = next(
            (p for p in [assets_dir / "music_bed.mp3", assets_dir / "music_bed.wav"] if p.exists()),
            None,
        )
        if skip_existing_media and existing_music:
            music_file = existing_music
            providers_used["music"] = "cached"
        else:
            music_file, m_prov, m_warn = generate_music_bed(
                prompt=music_cfg["prompt"],
                out_path=assets_dir / "music_bed.mp3",
                model=music_cfg.get("model", "lyria-3.5"),
                provider=provider,
                fallback_bpm=float(music_cfg.get("bpm", 124.0)),
                fallback_duration=target_duration + 4.0,
            )
            providers_used["music"] = m_prov
            if m_warn:
                warnings.append(m_warn)
        music_clock = analyze_music_beats(music_file, fps=fps, target_duration=target_duration)
        (proj_dir / "music_clock.json").write_text(json.dumps(music_clock, indent=2), encoding="utf-8")

    # 4. SFX PACK + TRANSIENT-ALIGNED CUE SHEET + -14 LUFS SIDECHAIN MASTERING
    sfx_catalog = synthesize_sfx_pack(sfx_dir)
    cuts = spec.get("cuts", {"scene2": 3.2, "scene3": 6.8})
    cut1 = float(cuts["scene2"])
    cut2 = float(cuts["scene3"])

    # Auto-rotate takes across visual actions so no two consecutive cuts reuse the same sound
    default_cues = [
        {"type": "whoosh", "path": sfx_catalog["whoosh"][0], "time": 0.14, "gain_db": -5.0, "align": "transient"},
        {"type": "whip", "path": sfx_catalog["whip"][0], "time": cut1, "gain_db": -2.5, "align": "transient"},
        {"type": "pop", "path": sfx_catalog["pop"][0], "time": cut1 + 0.18, "gain_db": -4.0, "align": "transient"},
        {"type": "pop", "path": sfx_catalog["pop"][1], "time": cut1 + 0.40, "gain_db": -4.0, "align": "transient"},
        {"type": "pop", "path": sfx_catalog["pop"][2], "time": cut1 + 0.62, "gain_db": -4.0, "align": "transient"},
        {"type": "riser", "path": sfx_catalog["riser"][0], "time": cut2, "gain_db": -4.5, "align": "peak"},
        {"type": "sub_drop", "path": sfx_catalog["sub_drop"][0], "time": cut2, "gain_db": -1.5, "align": "transient"},
        {"type": "click", "path": sfx_catalog["click"][0], "time": cut2 + 0.24, "gain_db": -5.5, "align": "transient"},
        {"type": "click", "path": sfx_catalog["click"][1], "time": cut2 + 0.42, "gain_db": -5.5, "align": "transient"},
    ]
    sfx_cues = spec.get("sfx_cues") or default_cues

    master_wav = out_dir / "master_audio.wav"
    audio_result = master_audio_mix(
        duration=target_duration,
        out_audio=master_wav,
        fps=fps,
        voice_wav=voice_wav,
        voice_delay_sec=voice_delay,
        music_path=music_file,
        music_entry_sec=float(music_clock.get("strongest_entry_sec", 0.0)),
        music_volume=float(music_cfg.get("volume", 0.25)),
        sfx_cues=sfx_cues,
    )

    # 5. WRITE DETERMINISTIC TIMELINE CONTRACT + RENDER VIA CHROME CDP + SHUTTER BLUR
    rel_bg = "/" + Path(gfx_manifest["bg_plate"]).relative_to(proj_dir).as_posix()
    rel_cutout = "/" + Path(gfx_manifest["cutout_rgba"]).relative_to(proj_dir).as_posix()
    rel_depth = "/" + Path(gfx_manifest["depth_map"]).relative_to(proj_dir).as_posix() if gfx_manifest.get("depth_map") else None

    timeline = {
        "title": spec.get("title", "ReelEngine Showcase"),
        "engine": mode,
        "orientation": fmt["orientation"],
        "resolution": fmt["resolution"],
        "width": width,
        "height": height,
        "logical_width": fmt["logical_w"],
        "logical_height": fmt["logical_h"],
        "device_scale_factor": fmt["dpr"],
        "fps": fps,
        "duration": target_duration,
        "shutter_angle": shutter_angle,
        "shutter_samples": shutter_samples,
        "cuts": {"scene2": cut1, "scene3": cut2},
        "copy": spec.get("copy", {}),
        "assets": {
            "bg_plate": rel_bg,
            "cutout_rgba": rel_cutout,
            "depth_map": rel_depth,
        },
        "voice_clock": voice_clock,
        "music_clock": {
            "bpm": music_clock.get("bpm", 124.0),
            "strongest_entry_sec": music_clock.get("strongest_entry_sec", 0.0),
            "beats": music_clock.get("beats", []),
            "energy_curve": music_clock.get("energy_curve", []),
        },
        "audio_mix": audio_result,
    }
    timeline_path = proj_dir / "timeline.json"
    timeline_path.write_text(json.dumps(timeline, indent=2), encoding="utf-8")

    default_name = spec.get("output_filename", "showcase_10s.mp4")
    if fmt["orientation"] != "portrait" or fmt["resolution"] != "1080p":
        stem = Path(default_name).stem
        out_mp4 = out_dir / f"{stem}_{fmt['orientation']}_{fmt['resolution']}.mp4"
        contact_sheet = out_dir / f"contact_sheet_{fmt['orientation']}_{fmt['resolution']}.png"
    else:
        out_mp4 = out_dir / default_name
        contact_sheet = out_dir / "contact_sheet.png"

    render_proc = run_cmd([
        "node", str(ENGINE_ROOT / "renderer" / "cdp_render.mjs"),
        "--project-dir", str(proj_dir),
        "--timeline", str(timeline_path),
        "--engine", mode,
        "--orientation", fmt["orientation"],
        "--resolution", fmt["resolution"],
        "--audio", str(master_wav),
        "--out", str(out_mp4),
        "--contact-sheet", str(contact_sheet),
        "--shutter-angle", str(shutter_angle),
        "--shutter-samples", str(shutter_samples),
    ])

    video_audit = audit_video(out_mp4)
    summary = {
        "status": "ok",
        "providers_used": providers_used,
        "warnings": warnings,
        "out_mp4": str(out_mp4),
        "contact_sheet": str(contact_sheet),
        "timeline_json": str(timeline_path),
        "voice_duration_sec": voice_clock["duration"],
        "music_bpm": music_clock.get("bpm"),
        "placed_sfx_count": len(audio_result["placed_sfx"]),
        "video_audit": video_audit,
        "render_stdout": render_proc.stdout.strip(),
    }
    (out_dir / "build_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="ReelEngine — AI Animated Motion Reels CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Run full pipeline from project.json -> 1080p or 4K MP4 (2.5D or 3D)")
    p_build.add_argument("project_json", help="Path to project.json")
    p_build.add_argument("--engine", choices=["25d", "3d"], default=None, help="25d (cutout parallax) or 3d (Three.js WebGL)")
    p_build.add_argument("--orientation", choices=["portrait", "landscape"], default=None, help="portrait (9:16) or landscape (16:9)")
    p_build.add_argument("--resolution", choices=["1080p", "4k"], default=None, help="Output resolution: 1080p or 4k")
    p_build.add_argument("--skip-existing-media", action="store_true", help="Reuse cached Gemini TTS/music/images")

    p_audit = sub.add_parser("audit", help="Inspect rendered MP4 streams, frame count, and LUFS loudness")
    p_audit.add_argument("mp4", help="Path to rendered MP4")

    args = parser.parse_args()
    if args.cmd == "build":
        res = build_project(
            Path(args.project_json),
            skip_existing_media=args.skip_existing_media,
            orientation=args.orientation,
            resolution=args.resolution,
            engine_mode=args.engine,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "audit":
        print(json.dumps(audit_video(Path(args.mp4)), indent=2))


if __name__ == "__main__":
    main()
