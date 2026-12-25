# ReelEngine

Deterministic AI-animated motion-graphics video engine for **Shorts, Reels, TikTok (`9:16` portrait)** and **YouTube / widescreen (`16:9` landscape)** — always rendered in **1080p** or **4K**.

## Architecture (5 Engine Pillars)

1. **The Master Clock** (`engine/master_clock.py`)
   - **Voice-as-Clock:** Synthesizes narration via `gemini-api tts` (`gemini-3.8-flash-tts`), transcribes with `gemini-api transcribe`, and aligns millisecond word timestamps & 2–3 word kinetic caption groups using NumPy RMS voice-activity segmentation (with local macOS TTS fallback).
   - **Music-as-Clock:** Pure NumPy STFT spectral-flux onset detector and autocorrelation BPM estimator generating a drift-free beat grid (`round(k * fps * 60 / BPM)`), strongest-bar entry offset, and per-frame energy curve.
2. **Graphics & 2.5D Pipeline** (`engine/graphics_25d.py`)
   - Generates portrait (`9:16`) or landscape (`16:9`) studio background plates and chroma-green hero renders via `gemini-api image` (with local 2× supersampled fallback).
   - Extracts clean RGBA foreground cutouts (border flood-fill chroma key, green-spill suppression, anti-aliased alpha feather) and grayscale depth maps so midground typography sits *behind* the foreground subject.
3. **Motion Choreography & Camera Rig** (`renderer/motion_choreography.js`, `renderer/stage.html`)
   - Closed-form analytical damped spring solver (`spring(t, { stiffness, damping, mass })`), role-based easings (`expoOut`, `power2InOut`, `power3In`, `backOut`), motivated transitions (`whipPanOffset`, `irisClip`), 2.5D multi-plane parallax camera rig, responsive portrait & landscape layouts, kinetic word-pop captions, and seeded film grain.
4. **The SFX, Foley & Audio Mastering Engine** (`engine/audio_master.py`)
   - `gemini-api music` (`lyria-3.5`) music bed (with procedural 124 BPM dark-tech fallback) + 48 kHz NumPy DSP micro-SFX pack (rotated takes of `whoosh`, `whip`, `pop`, `click`, `riser`, `sub_drop`).
   - Automatic transient onset detection aligns hits **+1 frame after the visual impact** (peak-aligned for risers).
   - Single-pass FFmpeg `-filter_complex` mastering: `adelay` + `sidechaincompress` auto-ducking + `amix=normalize=0` + `loudnorm=I=-14:TP=-1.5:LRA=11`.
5. **Deterministic Renderer + Optical Shutter-Angle Motion Blur** (`renderer/cdp_render.mjs`)
   - Zero-dependency Node.js Chrome DevTools Protocol (CDP) frame-stepper (`window.__REEL_CLOCK__.seek(t)`).
   - True multi-sample shutter-angle motion blur (`--shutter-angle 180 --shutter-samples 3`) averaged per output frame in FFmpeg (`tmix` + grouped `select`, zero cross-frame bleed).

## Visual Previews (10s Showcase)

**Portrait (`9:16` · `1080×1920` / `2160×3840`):**
![Portrait Contact Sheet](docs/contact_sheet_portrait.png)

**Landscape (`16:9` · `1920×1080` / `3840×2160`):**
![Landscape Contact Sheet](docs/contact_sheet_landscape.png)

## Supported Output Formats (Always 1080p or 4K)

| Orientation | `1080p` | `4k` (`deviceScaleFactor: 2`) |
| :--- | :--- | :--- |
| `portrait` (`9:16`) | `1080×1920` | `2160×3840` |
| `landscape` (`16:9`) | `1920×1080` | `3840×2160` |

## Requirements

- **Node.js** v22+ (uses native `WebSocket`, zero npm dependencies)
- **Python** 3.11+ (`numpy`, `pillow`, `mcp`)
- **FFmpeg** & **FFprobe**
- **Google Chrome / Chromium**
- **Optional:** [`gemini-api`](https://github.com/google-gemini/gemini-api-cli) CLI configured via `gemini-api configure --api-key "<YOUR_KEY>"` (stored in your OS keychain — **never committed to git**).

## Quick Start

```bash
# Portrait 1080p (1080x1920)
python3 reel_engine.py build showcase_10s/project.json --orientation portrait --resolution 1080p

# Landscape 1080p (1920x1080)
python3 reel_engine.py build showcase_10s/project.json --orientation landscape --resolution 1080p

# Landscape 4K (3840x2160) or Portrait 4K (2160x3840)
python3 reel_engine.py build showcase_10s/project.json --orientation landscape --resolution 4k

# Audit rendered video streams, frame count, and EBU R128 loudness (LUFS / dBTP)
python3 reel_engine.py audit showcase_10s/out/showcase_10s.mp4
```

## MCP Server

Register `mcp/reel_engine_mcp.py` (see `mcp/mcp_config.json`) to expose 7 MCP tools:
`reel_create_voice_clock`, `reel_generate_25d_assets`, `reel_generate_music_and_sfx`, `reel_master_audio`, `reel_render_video`, `reel_build_project`, and `reel_audit_video`.
