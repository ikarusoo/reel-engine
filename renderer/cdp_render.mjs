#!/usr/bin/env node
/**
 * ReelEngine — Deterministic Chromium CDP Frame-Stepping Renderer
 * with True Optical Multi-Sample Shutter-Angle Motion Blur
 * (renderer/cdp_render.mjs)
 *
 * Zero external npm dependencies (uses Node 26 native WebSocket + http + child_process).
 *
 * How optical shutter-angle motion blur works:
 *   For output frame `n` at time `t_n = n / fps`, when `shutterSamples = S > 1`
 *   and `shutterAngle = A` degrees (default 180° cinema shutter), we sample `S`
 *   sub-frames across `[t_n - window/2, t_n + window/2]` where `window = (A/360)/fps`,
 *   pipe all `S` PNG frames straight into FFmpeg stdin, and apply exact grouped
 *   temporal averaging:
 *     tmix=frames=S:weights='...', select='eq(mod(n,S),S-1)', setpts=N/(FPS*TB)
 *   Zero bleed between adjacent output frames; true optical blur on EVERY layer!
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
};

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k.startsWith("--")) {
      const key = k.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        args[key] = true;
      } else {
        args[key] = next;
        i++;
      }
    }
  }
  return args;
}

function findChromeBinary() {
  const candidates = [
    process.env.CHROME_PATH,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("Chrome/Chromium binary not found. Set CHROME_PATH.");
}

function startStaticServer(roots) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      const cleanRel = urlPath.replace(/^\/+/, "");

      for (const { prefix, dir } of roots) {
        if (prefix === "" || cleanRel.startsWith(prefix)) {
          const rel = prefix ? cleanRel.slice(prefix.length) : cleanRel;
          const filePath = path.resolve(dir, rel || "stage.html");
          if (filePath.startsWith(path.resolve(dir)) && fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
            const ext = path.extname(filePath).toLowerCase();
            res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
            fs.createReadStream(filePath).pipe(res);
            return;
          }
        }
      }
      res.writeHead(404);
      res.end("Not found");
    });
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

async function launchChromeCDP(chromePath, width, height) {
  const userDataDir = fs.mkdtempSync("/tmp/reel-engine-chrome-");
  const proc = spawn(chromePath, [
    "--headless=new",
    "--remote-debugging-port=0",
    `--user-data-dir=${userDataDir}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--disable-gpu-sandbox",
    "--mute-audio",
    "--hide-scrollbars",
    `--window-size=${width},${height}`,
    "about:blank",
  ], { stdio: ["ignore", "pipe", "pipe"] });

  const wsUrl = await new Promise((resolve, reject) => {
    let stderrBuf = "";
    const timer = setTimeout(() => reject(new Error(`Chrome CDP startup timeout.\n${stderrBuf}`)), 15000);
    proc.stderr.on("data", (chunk) => {
      stderrBuf += chunk.toString();
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Chrome exited early (${code}): ${stderrBuf}`));
    });
  });

  // Get first page target WS URL
  const httpOrigin = wsUrl.replace(/^ws:\/\//, "http://").replace(/\/devtools\/.*$/, "");
  const targets = await (await fetch(`${httpOrigin}/json/list`)).json();
  const pageTarget = targets.find((t) => t.type === "page") || targets[0];
  if (!pageTarget?.webSocketDebuggerUrl) {
    throw new Error("Could not find Chrome page target for CDP.");
  }

  const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });

  let nextId = 1;
  const pending = new Map();
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(typeof ev.data === "string" ? ev.data : ev.data.toString());
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
      else resolve(msg.result);
    }
  });

  function send(method, params = {}) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async function close() {
    try { ws.close(); } catch {}
    try { proc.kill("SIGTERM"); } catch {}
    try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
  }

  return { send, close };
}

function writeBufferSafe(stream, buf) {
  return new Promise((resolve, reject) => {
    if (stream.write(buf)) {
      resolve();
    } else {
      const onDrain = () => {
        stream.off("error", onError);
        resolve();
      };
      const onError = (err) => {
        stream.off("drain", onDrain);
        reject(err);
      };
      stream.once("drain", onDrain);
      stream.once("error", onError);
    }
  });
}

async function main() {
  const args = parseArgs(process.argv);
  const projectDir = path.resolve(args["project-dir"] || ".");
  const timelinePath = path.resolve(args["timeline"] || path.join(projectDir, "timeline.json"));
  const rendererDir = path.resolve(path.dirname(new URL(import.meta.url).pathname));
  const outMp4 = args["out"] ? path.resolve(args["out"]) : null;
  const audioPath = args["audio"] ? path.resolve(args["audio"]) : null;
  const contactSheet = args["contact-sheet"] ? path.resolve(args["contact-sheet"]) : null;

  const timeline = JSON.parse(fs.readFileSync(timelinePath, "utf-8"));
  const engineMode = String(args["engine"] || timeline.engine || "25d").toLowerCase();
  const customStage = args["stage"] ? path.resolve(args["stage"]) : null;
  const orientation = String(args["orientation"] || timeline.orientation || "portrait").toLowerCase();
  if (orientation !== "portrait" && orientation !== "landscape") {
    throw new Error(`Invalid orientation "${orientation}". Must be "portrait" or "landscape".`);
  }
  const resolution = String(args["resolution"] || timeline.resolution || "1080p").toLowerCase();
  if (resolution !== "1080p" && resolution !== "4k") {
    throw new Error(`Invalid resolution "${resolution}". ReelEngine only renders in "1080p" or "4k".`);
  }

  // Logical CSS layout is 1080x1920 (portrait) or 1920x1080 (landscape).
  // 4K renders at deviceScaleFactor=2 for razor-sharp native 2160x3840 or 3840x2160 pixels!
  const logicalWidth = orientation === "landscape" ? 1920 : 1080;
  const logicalHeight = orientation === "landscape" ? 1080 : 1920;
  const deviceScaleFactor = resolution === "4k" ? 2 : 1;
  const outputWidth = logicalWidth * deviceScaleFactor;
  const outputHeight = logicalHeight * deviceScaleFactor;

  const fps = Number(args["fps"] || timeline.fps || 30);
  const duration = Number(args["duration"] || timeline.duration || 10.0);
  const shutterAngle = Number(args["shutter-angle"] ?? timeline.shutter_angle ?? 180);
  const shutterSamples = Math.max(1, Number(args["shutter-samples"] ?? timeline.shutter_samples ?? 3));

  const engineRoot = path.resolve(rendererDir, "..");
  const { server, port } = await startStaticServer([
    { prefix: "vendor/", dir: path.join(engineRoot, "node_modules", "three", "build") },
    { prefix: "engine/", dir: path.join(engineRoot, "engine") },
    { prefix: "renderer/", dir: rendererDir },
    { prefix: "", dir: projectDir },
  ]);

  const chromePath = findChromeBinary();
  const cdp = await launchChromeCDP(chromePath, logicalWidth, logicalHeight);

  try {
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: logicalWidth,
      height: logicalHeight,
      deviceScaleFactor,
      mobile: false,
    });

    const stageUrlPath = customStage
      ? "/" + path.relative(projectDir, customStage).split(path.sep).join("/")
      : (engineMode === "3d" ? "/renderer/stage_3d.html" : "/renderer/stage.html");
    await cdp.send("Page.navigate", { url: `http://127.0.0.1:${port}${stageUrlPath}?orientation=${orientation}` });

    // Wait for __REEL_CLOCK__.ready (all fonts & 2.5D images decoded)
    await cdp.send("Runtime.evaluate", {
      expression: `(async () => {
        for (let i = 0; i < 200; i++) {
          if (window.__REEL_CLOCK__ && window.__REEL_CLOCK__.ready) {
            await window.__REEL_CLOCK__.ready;
            return "ready";
          }
          await new Promise(r => setTimeout(r, 25));
        }
        throw new Error("Stage clock ready timeout");
      })()`,
      awaitPromise: true,
    });

    async function captureAt(tSec, format = "png") {
      await cdp.send("Runtime.evaluate", {
        expression: `new Promise(res => {
          window.__REEL_CLOCK__.seek(${tSec.toFixed(6)});
          requestAnimationFrame(() => requestAnimationFrame(res));
        })`,
        awaitPromise: true,
      });
      const res = await cdp.send("Page.captureScreenshot", {
        format,
        ...(format === "jpeg" ? { quality: 95 } : {}),
        captureBeyondViewport: false,
      });
      return Buffer.from(res.data, "base64");
    }

    // Mode 1: Visual QA contact sheet (fast 6-frame strip)
    if (contactSheet) {
      const tmpDir = fs.mkdtempSync("/tmp/reel-sheet-");
      const stamps = [0.6, 2.2, 3.22, 4.8, 6.84, Math.max(0, duration - 0.6)];
      const frameFiles = [];
      for (let i = 0; i < stamps.length; i++) {
        const buf = await captureAt(stamps[i], "png");
        const fp = path.join(tmpDir, `f_${i}.png`);
        fs.writeFileSync(fp, buf);
        frameFiles.push(fp);
      }
      fs.mkdirSync(path.dirname(contactSheet), { recursive: true });
      await new Promise((resolve, reject) => {
        const ff = spawn("ffmpeg", [
          "-y", "-v", "error",
          ...frameFiles.flatMap((f) => ["-i", f]),
          "-filter_complex",
          `[0:v][1:v][2:v][3:v][4:v][5:v]hstack=inputs=6,scale=1920:-1[out]`,
          "-map", "[out]",
          contactSheet,
        ]);
        let err = "";
        ff.stderr.on("data", (d) => (err += d.toString()));
        ff.on("close", (code) => (code === 0 ? resolve() : reject(new Error(err))));
      });
      fs.rmSync(tmpDir, { recursive: true, force: true });
      console.log(JSON.stringify({ status: "ok", contact_sheet: contactSheet, timestamps: stamps }));
    }

    // Mode 2: Full deterministic MP4 render with optical multi-sample shutter-angle motion blur
    if (outMp4) {
      fs.mkdirSync(path.dirname(outMp4), { recursive: true });
      const totalFrames = Math.round(duration * fps);
      const shutterWindowSec = (shutterAngle / 360.0) * (1.0 / fps);
      const effectiveSamples = shutterAngle > 0 ? shutterSamples : 1;

      // Build triangular center-weighted shutter weights for natural optical motion blur
      let vf = `format=yuv420p`;
      if (effectiveSamples > 1) {
        const weights = [];
        for (let k = 0; k < effectiveSamples; k++) {
          const dist = Math.abs(k - (effectiveSamples - 1) / 2);
          weights.push((effectiveSamples - dist).toFixed(2));
        }
        vf = `tmix=frames=${effectiveSamples}:weights='${weights.join(" ")}',select='eq(mod(n\\,${effectiveSamples})\\,${effectiveSamples - 1})',setpts=N/(${fps}*TB),format=yuv420p`;
      }

      const ffArgs = [
        "-y", "-v", "error",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-r", String(fps * effectiveSamples),
        "-i", "-",
      ];
      if (audioPath && fs.existsSync(audioPath)) {
        ffArgs.push("-i", audioPath);
      }
      ffArgs.push(
        "-vf", vf,
        "-r", String(fps),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-movflags", "+faststart",
      );
      if (audioPath && fs.existsSync(audioPath)) {
        ffArgs.push("-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest");
      }
      ffArgs.push(outMp4);

      const ff = spawn("ffmpeg", ffArgs, { stdio: ["pipe", "pipe", "pipe"] });
      let ffErr = "";
      ff.stderr.on("data", (d) => (ffErr += d.toString()));

      const t0 = Date.now();
      for (let n = 0; n < totalFrames; n++) {
        const baseT = n / fps;
        for (let k = 0; k < effectiveSamples; k++) {
          const offset = effectiveSamples === 1
            ? 0
            : ((k / (effectiveSamples - 1)) - 0.5) * shutterWindowSec;
          const subT = Math.max(0, Math.min(duration, baseT + offset));
          const frameBuf = await captureAt(subT, "jpeg");
          await writeBufferSafe(ff.stdin, frameBuf);
        }
        if ((n + 1) % 30 === 0 || n === totalFrames - 1) {
          const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
          process.stderr.write(`[cdp_render] frame ${n + 1}/${totalFrames} (${effectiveSamples}x shutter) — ${elapsed}s\n`);
        }
      }

      ff.stdin.end();
      await new Promise((resolve, reject) => {
        ff.on("close", (code) => {
          if (code === 0) resolve();
          else reject(new Error(`FFmpeg render failed (${code}): ${ffErr}`));
        });
      });

      const elapsedSec = Number(((Date.now() - t0) / 1000).toFixed(2));
      console.log(JSON.stringify({
        status: "ok",
        out_mp4: outMp4,
        orientation,
        resolution,
        width: outputWidth,
        height: outputHeight,
        device_scale_factor: deviceScaleFactor,
        fps,
        duration,
        total_frames: totalFrames,
        shutter_angle: shutterAngle,
        shutter_samples: effectiveSamples,
        render_seconds: elapsedSec,
      }));
    }
  } finally {
    await cdp.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
