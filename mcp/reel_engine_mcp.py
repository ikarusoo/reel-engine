#!/usr/bin/env python3
"""
ReelEngine MCP Server (mcp/reel_engine_mcp.py)

Exposes all 5 AI Motion-Reels Engine subsystems over Model Context Protocol (stdio):
  - reel_create_voice_clock     : Gemini TTS + transcription + word-level clock JSON
  - reel_generate_25d_assets    : Gemini 9:16 plate + RGBA chroma cutout + depth map
  - reel_generate_music_and_sfx : Lyria music + BPM/energy clock + rotated micro-SFX pack
  - reel_master_audio           : Transient-aligned SFX + sidechain ducked BGM + -14 LUFS WAV
  - reel_render_video           : Deterministic Chrome CDP + multi-sample shutter blur -> MP4
  - reel_build_project          : End-to-end build from project.json -> verified MP4
  - reel_audit_video            : FFprobe + FFmpeg EBU R128 / LUFS verification
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

ENGINE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE_ROOT))
sys.path.insert(0, str(ENGINE_ROOT / "engine"))

from audio_master import generate_music_bed, master_audio_mix, synthesize_sfx_pack
from graphics_25d import build_25d_asset_pack
from master_clock import (
    align_words_to_audio,
    analyze_music_beats,
    build_caption_groups,
    run_cmd,
    synthesize_voiceover,
    transcribe_audio_json,
)
from reel_engine import audit_video, build_project

mcp = _MCPServer("reel-engine")


@mcp.tool()
def reel_create_voice_clock(
    text: str,
    out_dir: str,
    voice: str = "Kore",
    style: str = "energetic, crisp documentary explainer",
) -> str:
    """Synthesize voiceover with Gemini TTS and return millisecond word timestamps & caption groups."""
    out = Path(out_dir)
    wav, prov, warn = synthesize_voiceover(text=text, out_wav=out / "voiceover.wav", voice=voice, style=style)
    try:
        tx = transcribe_audio_json(wav, out / "voiceover.transcript.json")
    except Exception as exc:
        tx = {"warning": str(exc)}
    clock = align_words_to_audio(text, wav, tx)
    clock["audio_path"] = str(wav)
    clock["caption_groups"] = build_caption_groups(clock["words"], max_words=3)
    clock_path = out / "voice_clock.json"
    clock_path.write_text(json.dumps(clock, indent=2), encoding="utf-8")
    return json.dumps({"status": "ok", "provider": prov, "warning": warn, "wav": str(wav), "clock_json": str(clock_path), "duration": clock["duration"], "words": len(clock["words"])}, indent=2)


@mcp.tool()
def reel_generate_25d_assets(
    bg_prompt: str,
    subject_prompt: str,
    out_dir: str,
    aspect_ratio: str = "9:16",
    image_size: str = "1K",
) -> str:
    """Generate a 9:16 Gemini background plate, RGBA foreground cutout (chroma-keyed & despilled), and 2.5D depth map."""
    manifest = build_25d_asset_pack(
        bg_prompt=bg_prompt,
        subject_prompt=subject_prompt,
        out_dir=Path(out_dir),
        aspect_ratio=aspect_ratio,
        image_size=image_size,
    )
    return json.dumps({"status": "ok", **manifest}, indent=2)


@mcp.tool()
def reel_generate_music_and_sfx(
    music_prompt: str,
    out_dir: str,
    fps: int = 30,
    target_duration: float = 10.0,
) -> str:
    """Generate a Lyria music bed, analyze its BPM/beat grid/energy curve, and synthesize a rotated micro-SFX pack."""
    out = Path(out_dir)
    music_path, prov, warn = generate_music_bed(music_prompt, out / "music_bed.mp3")
    music_clock = analyze_music_beats(music_path, fps=fps, target_duration=target_duration)
    (out / "music_clock.json").write_text(json.dumps(music_clock, indent=2), encoding="utf-8")
    sfx_catalog = synthesize_sfx_pack(out / "sfx")
    return json.dumps({
        "status": "ok",
        "provider": prov,
        "warning": warn,
        "music_path": str(music_path),
        "bpm": music_clock["bpm"],
        "strongest_entry_sec": music_clock["strongest_entry_sec"],
        "sfx_catalog": sfx_catalog,
    }, indent=2)


@mcp.tool()
def reel_master_audio(
    duration: float,
    out_wav: str,
    voice_wav: str = "",
    voice_delay_sec: float = 0.25,
    music_path: str = "",
    music_entry_sec: float = 0.0,
    music_volume: float = 0.25,
    sfx_cues_json: str = "[]",
    fps: int = 30,
) -> str:
    """Mix voiceover, sidechain-ducked music, and transient-aligned SFX into a -14 LUFS / -1.5 dBTP WAV."""
    cues = json.loads(sfx_cues_json)
    res = master_audio_mix(
        duration=duration,
        out_audio=Path(out_wav),
        fps=fps,
        voice_wav=Path(voice_wav) if voice_wav else None,
        voice_delay_sec=voice_delay_sec,
        music_path=Path(music_path) if music_path else None,
        music_entry_sec=music_entry_sec,
        music_volume=music_volume,
        sfx_cues=cues,
    )
    return json.dumps({"status": "ok", **res}, indent=2)


@mcp.tool()
def reel_render_video(
    project_dir: str,
    timeline_json: str,
    out_mp4: str,
    engine_mode: str = "25d",
    orientation: str = "portrait",
    resolution: str = "1080p",
    audio_wav: str = "",
    contact_sheet_png: str = "",
    shutter_angle: float = 180.0,
    shutter_samples: int = 3,
) -> str:
    """Render a deterministic 1080p or 4K MP4 (portrait 9:16 or landscape 16:9) in 2.5D or Three.js 3D WebGL."""
    cmd = [
        "node", str(ENGINE_ROOT / "renderer" / "cdp_render.mjs"),
        "--project-dir", project_dir,
        "--timeline", timeline_json,
        "--engine", engine_mode,
        "--orientation", orientation,
        "--resolution", resolution,
        "--out", out_mp4,
        "--shutter-angle", str(shutter_angle),
        "--shutter-samples", str(shutter_samples),
    ]
    if audio_wav:
        cmd.extend(["--audio", audio_wav])
    if contact_sheet_png:
        cmd.extend(["--contact-sheet", contact_sheet_png])
    proc = run_cmd(cmd)
    return proc.stdout.strip()


@mcp.tool()
def reel_build_project(
    project_json_path: str,
    engine_mode: str = "25d",
    orientation: str = "portrait",
    resolution: str = "1080p",
    skip_existing_media: bool = False,
) -> str:
    """Run the full ReelEngine build from project.json in 2.5D or 3D WebGL (portrait/landscape, 1080p/4K)."""
    res = build_project(
        Path(project_json_path),
        skip_existing_media=skip_existing_media,
        orientation=orientation,
        resolution=resolution,
        engine_mode=engine_mode,
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def reel_audit_video(mp4_path: str) -> str:
    """Audit rendered MP4 resolution, fps, frame count, codecs, and EBU R128 loudness (LUFS / dBTP)."""
    return json.dumps(audit_video(Path(mp4_path)), indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
