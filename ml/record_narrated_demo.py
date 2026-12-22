#!/usr/bin/env python3
"""
FurSight v2.0 — Live-Browser Narrated 1080p Demo Video Recorder
- Natural neural English voiceover via edge-tts (en-US-AndrewNeural)
- Real live Playwright Chromium recording at 1920x1080 with smooth animated custom cursor
- Tight intro/outro cards, zero static hold > 4s, readable zoom callout on ML & Economics metrics
- Final H.264 (30fps) + AAC (48kHz) MP4 verified with ffprobe
"""

import asyncio
import json
import math
import shutil
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import edge_tts
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path("/workspace/petfinder-ai-fur-good")
APP_DIR = ROOT / "app"
SUB_DIR = ROOT / "submission"
WORK_DIR = SUB_DIR / "_live_video_build"
WORK_DIR.mkdir(parents=True, exist_ok=True)

VOICE = "en-US-AndrewNeural"
RATE = "+6%"

SCENES = [
    (
        "01_intro",
        "Meet FurSight — zero-server browser AI for PetFinder.my.",
    ),
    (
        "02_feed_sponsor",
        "On PetFinder.my, twenty-eight percent of shelter pets wait over one hundred days without adoption. FurSight scores every listing live in the browser with our sixty-two kilobyte LightGBM, logistic regression, and TF-IDF ensemble, surfacing critical-priority dogs and cats with transparent risk drivers. Donors can fund transparent micro-sponsorships like a thirty-ringgit weekly food grant, with ninety-seven percent going straight to shelter care.",
    ),
    (
        "03_live_scorer",
        "Shelters can also score any brand-new pet profile live before publishing. Watch as our client-side ensemble evaluates sixty listing-time tabular and text features in under fifteen milliseconds — with zero API calls and zero server GPUs.",
    ),
    (
        "04_photo_coach",
        "Because pets with poor or missing photos face double the overlooked risk, our Photo Appeal Coach runs full pixel computer vision locally on HTML5 Canvas. One click applies adaptive shadow recovery, warm daylight balance, and sharpening. Dragging the interactive Before and After slider reveals the dramatic transformation on a real dim kennel photo — paired with an optional twelve-ringgit Pro Pass that funds shelter care.",
    ),
    (
        "05_adoption_booster",
        "To drive organic community engagement without bot abuse, Adoption Booster generates print-sharp ten-eighty by ten-eighty shareable adoption cards featuring each pet's real photo, backed by client-side twelve-bit SHA-256 Hashcash Proof-of-Work and per-pet cooldowns so automated bots cannot farm sponsor-matched food grants.",
    ),
    (
        "06_model_economics",
        "Under strict five-fold GroupKFold validation across all fourteen thousand nine hundred ninety-three PetFinder profiles with zero RescuerID leakage, FurSight achieves zero point five four eight one PR-AUC, zero point seven five nine six ROC-AUC, and sixty-seven point one percent precision in the top risk decile — a two point four times lift. And because inference runs one hundred percent in the browser, hosting costs stay zero dollars per thousand monthly active users as shelter funding scales.",
    ),
    (
        "07_outro",
        "FurSight: publication-grade ML, zero server cost, real impact. Try the live demo on GitHub Pages.",
    ),
]


def run_cmd(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr}")
    return res.stdout


def probe_duration(path: Path) -> float:
    out = run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ])
    return float(out.strip())


async def generate_voiceovers():
    durations = {}
    for sid, text in SCENES:
        mp3_path = WORK_DIR / f"{sid}.mp3"
        if not mp3_path.exists() or mp3_path.stat().st_size < 1000:
            for attempt in range(4):
                try:
                    comm = edge_tts.Communicate(text, voice=VOICE, rate=RATE)
                    await comm.save(str(mp3_path))
                    if mp3_path.stat().st_size >= 1000:
                        break
                except Exception as e:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(1.5 * (attempt + 1))
        durations[sid] = probe_duration(mp3_path)
        print(f"  TTS {sid}: {durations[sid]:.2f}s")
    return durations


def load_font(size, bold=False, serif=False):
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
        if serif else
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def render_outro_card(path: Path):
    W, H = 1920, 1080
    img = Image.new("RGB", (W, H), (28, 25, 23))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, W, 10], fill=(180, 83, 9))
    draw.rectangle([0, H - 10, W, H], fill=(15, 118, 110))

    f_tag = load_font(22, bold=True)
    f_title = load_font(94, bold=True, serif=True)
    f_sub = load_font(34, bold=False)
    f_stat = load_font(34, bold=True)
    f_stat_sub = load_font(20, bold=False)
    f_url = load_font(26, bold=True)

    tag = "KAGGLE · PETFINDER.MY AI FUR GOOD ($50,000)"
    tw = draw.textbbox((0, 0), tag, font=f_tag)[2]
    draw.text(((W - tw) // 2, 160), tag, font=f_tag, fill=(251, 191, 36))

    title = "FurSight"
    tw = draw.textbbox((0, 0), title, font=f_title)[2]
    draw.text(((W - tw) // 2, 224), title, font=f_title, fill=(250, 250, 249))

    sub = "Zero-Server Browser AI for Overlooked Shelter Pets"
    tw = draw.textbbox((0, 0), sub, font=f_sub)[2]
    draw.text(((W - tw) // 2, 350), sub, font=f_sub, fill=(214, 211, 209))

    stats = [
        ("0.5481 PR-AUC", "ROC-AUC 0.7596 · 2.40× lift"),
        ("62.0 KB JSON", "160-tree LGB + LR + TF-IDF"),
        ("$0.00 / 1k MAU", "100% Client-Side Inference"),
    ]
    cw, ch, gap = 470, 148, 36
    total_w = 3 * cw + 2 * gap
    sx = (W - total_w) // 2
    sy = 460
    for i, (v, s) in enumerate(stats):
        x0 = sx + i * (cw + gap)
        draw.rounded_rectangle([x0, sy, x0 + cw, sy + ch], radius=16, fill=(41, 37, 36), outline=(87, 83, 78), width=2)
        vw = draw.textbbox((0, 0), v, font=f_stat)[2]
        sw = draw.textbbox((0, 0), s, font=f_stat_sub)[2]
        col = (251, 191, 36) if i == 0 else (94, 234, 212) if i == 2 else (255, 255, 255)
        draw.text((x0 + (cw - vw) // 2, sy + 32), v, font=f_stat, fill=col)
        draw.text((x0 + (cw - sw) // 2, sy + 92), s, font=f_stat_sub, fill=(214, 211, 209))

    url1 = "Live Demo: https://illiapliukhin.github.io/fursight-petfinder-ai/"
    url2 = "Open Source (MIT): github.com/illiapliukhin/fursight-petfinder-ai"
    for idx, u in enumerate([url1, url2]):
        uw = draw.textbbox((0, 0), u, font=f_url)[2]
        draw.text(((W - uw) // 2, 710 + idx * 54), u, font=f_url, fill=(250, 250, 249) if idx == 0 else (168, 162, 158))

    img.save(path, "PNG", optimize=True)


CURSOR_INIT_JS = """
(() => {
  if (document.getElementById('fursight-cursor')) return;
  const cur = document.createElement('div');
  cur.id = 'fursight-cursor';
  cur.innerHTML = '<svg width="30" height="30" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M4 3L11.5 24L14.8 15.5L23.5 12.2L4 3Z" fill="#1c1917" stroke="#ffffff" stroke-width="2" stroke-linejoin="round"/></svg>';
  Object.assign(cur.style, {
    position: 'fixed', left: '960px', top: '540px', width: '30px', height: '30px',
    pointerEvents: 'none', zIndex: '999999', transform: 'translate(-4px, -3px)',
    filter: 'drop-shadow(0 3px 6px rgba(0,0,0,0.38))', transition: 'transform 0.08s ease'
  });
  document.body.appendChild(cur);

  window.__fsCur = { x: 960, y: 540 };
  window.__moveCursor = (tx, ty, ms = 550) => new Promise(resolve => {
    const sx = window.__fsCur.x, sy = window.__fsCur.y;
    const t0 = performance.now();
    const step = (now) => {
      const p = Math.min(1, (now - t0) / Math.max(1, ms));
      const e = p < 0.5 ? 4*p*p*p : 1 - Math.pow(-2*p + 2, 3)/2;
      const cx = sx + (tx - sx) * e;
      const cy = sy + (ty - sy) * e;
      cur.style.left = cx + 'px';
      cur.style.top = cy + 'px';
      window.__fsCur = { x: cx, y: cy };
      if (p < 1) requestAnimationFrame(step); else resolve();
    };
    requestAnimationFrame(step);
  });
  window.__clickRipple = (x, y) => {
    const r = document.createElement('div');
    Object.assign(r.style, {
      position: 'fixed', left: (x - 18) + 'px', top: (y - 18) + 'px',
      width: '36px', height: '36px', borderRadius: '50%',
      border: '3px solid #b45309', pointerEvents: 'none', zIndex: '999998',
      transform: 'scale(0.4)', opacity: '0.95',
      transition: 'transform 0.35s ease-out, opacity 0.35s ease-out'
    });
    document.body.appendChild(r);
    requestAnimationFrame(() => { r.style.transform = 'scale(1.6)'; r.style.opacity = '0'; });
    setTimeout(() => r.remove(), 380);
  };
})();
"""


def smooth_click(page, selector, move_ms=520, pause_after=0.35):
    loc = page.locator(selector).first
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box:
        cx = box["x"] + box["width"] / 2
        cy = box["y"] + box["height"] / 2
        page.evaluate(f"window.__moveCursor({cx}, {cy}, {move_ms})")
        page.evaluate(f"window.__clickRipple({cx}, {cy})")
    loc.click()
    time.sleep(pause_after)


def smooth_scroll(page, target_y, steps=28, total_s=1.2):
    cur_y = page.evaluate("window.scrollY")
    for i in range(1, steps + 1):
        p = i / steps
        e = 0.5 - 0.5 * math.cos(math.pi * p)
        page.evaluate(f"window.scrollTo(0, {cur_y + (target_y - cur_y) * e})")
        time.sleep(total_s / steps)


def record_scene_video(port: int, sid: str, target_dur: float, action_fn):
    rec_dir = WORK_DIR / f"rec_{sid}"
    if rec_dir.exists():
        shutil.rmtree(rec_dir)
    rec_dir.mkdir(parents=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome")
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            record_video_dir=str(rec_dir),
            record_video_size={"width": 1920, "height": 1080},
        )
        page = context.new_page()
        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
        page.wait_for_selector(".pet-card img", timeout=10000)
        page.evaluate("""async () => {
          const imgs = Array.from(document.querySelectorAll('.pet-card img'));
          imgs.forEach(im => { im.loading = 'eager'; });
          await Promise.all(imgs.map(im => im.complete ? Promise.resolve() : new Promise(r => { im.onload = r; im.onerror = r; })));
        }""")
        page.evaluate(CURSOR_INIT_JS)
        t0 = time.monotonic()
        action_fn(page, target_dur, t0)
        rem = target_dur - (time.monotonic() - t0)
        if rem > 0.1:
            time.sleep(rem)
        video_path = Path(page.video.path())
        context.close()
        browser.close()
    return video_path


def act_feed_sponsor(page, dur, t0):
    time.sleep(0.8)
    smooth_scroll(page, 260, steps=30, total_s=1.4)
    time.sleep(1.5)
    smooth_scroll(page, 620, steps=30, total_s=1.5)
    time.sleep(1.5)
    smooth_scroll(page, 220, steps=26, total_s=1.2)
    smooth_click(page, "#filter-tier", move_ms=550, pause_after=0.3)
    page.select_option("#filter-tier", "high")
    time.sleep(1.2)
    smooth_click(page, ".btn-sponsor", move_ms=600, pause_after=0.8)
    smooth_click(page, '.tier-option[data-rm="30"]', move_ms=520, pause_after=0.9)
    smooth_click(page, "#sp-confirm", move_ms=520, pause_after=1.0)
    smooth_scroll(page, 0, steps=26, total_s=1.2)
    page.evaluate("window.__moveCursor(420, 210, 600)")
    time.sleep(1.0)


def act_live_scorer(page, dur, t0):
    time.sleep(0.6)
    smooth_click(page, "#btn-open-scorer", move_ms=550, pause_after=0.7)
    smooth_click(page, "#sc-age", move_ms=420, pause_after=0.2)
    page.fill("#sc-age", "48")
    smooth_click(page, "#sc-photos", move_ms=420, pause_after=0.2)
    page.fill("#sc-photos", "0")
    time.sleep(0.5)
    smooth_click(page, "#sc-run", move_ms=480, pause_after=1.8)
    smooth_click(page, "#sc-photos", move_ms=420, pause_after=0.2)
    page.fill("#sc-photos", "5")
    page.select_option("#sc-ster", "1")
    smooth_click(page, "#sc-run", move_ms=480, pause_after=1.8)


def act_photo_coach(page, dur, t0):
    smooth_click(page, '[data-tab="photo"]', move_ms=450, pause_after=0.9)
    smooth_scroll(page, 130, steps=20, total_s=0.8)
    time.sleep(1.2)
    smooth_click(page, "#btn-enhance", move_ms=550, pause_after=1.0)
    box = page.locator("#ba-compare").bounding_box()
    if box:
        cy = box["y"] + box["height"] * 0.5
        for pct in [0.18, 0.84, 0.25, 0.72, 0.50]:
            tx = box["x"] + box["width"] * pct
            page.evaluate(f"window.__moveCursor({tx}, {cy}, 700)")
            page.evaluate("""(p) => {
              const el = document.getElementById('ba-compare');
              const sl = document.getElementById('ba-slider');
              el.style.setProperty('--split', Math.round(p*100) + '%');
              sl.value = String(Math.round(p*100));
            }""", pct)
            time.sleep(0.85)
    smooth_click(page, "#btn-pro-sim", move_ms=550, pause_after=1.2)


def act_adoption_booster(page, dur, t0):
    smooth_click(page, '[data-tab="booster"]', move_ms=450, pause_after=1.0)
    smooth_scroll(page, 130, steps=20, total_s=0.8)
    time.sleep(1.5)
    smooth_click(page, "#booster-pet-select", move_ms=500, pause_after=0.4)
    page.select_option("#booster-pet-select", "1")
    time.sleep(1.4)
    smooth_click(page, "#btn-verify-boost", move_ms=550, pause_after=2.0)
    box = page.locator("#pow-output").bounding_box()
    if box:
        page.evaluate(f"window.__moveCursor({box['x'] + box['width']*0.5}, {box['y'] + box['height']*0.5}, 600)")
    time.sleep(1.5)


def act_model_economics(page, dur, t0):
    smooth_click(page, '[data-tab="economics"]', move_ms=450, pause_after=1.5)
    time.sleep(1.8)
    smooth_scroll(page, 540, steps=30, total_s=1.5)
    time.sleep(1.8)
    box = page.locator("#econ-mau").bounding_box()
    if box:
        cy = box["y"] + box["height"] / 2
        for val in [20000, 35000, 50000]:
            frac = (val - 1000) / (100000 - 1000)
            tx = box["x"] + box["width"] * frac
            page.evaluate(f"window.__moveCursor({tx}, {cy}, 550)")
            page.evaluate("""(v) => {
              const el = document.getElementById('econ-mau');
              el.value = String(v);
              el.dispatchEvent(new Event('input', { bubbles: true }));
            }""", val)
            time.sleep(0.95)
    kbox = page.locator("#econ-cost-per-1k").bounding_box()
    if kbox:
        page.evaluate(f"window.__moveCursor({kbox['x'] + 40}, {kbox['y'] + 10}, 550)")
    time.sleep(1.5)


def make_still_clip(img_path: Path, audio_path: Path, out_mp4: Path, dur: float):
    frames = max(1, int(round(dur * 30)))
    vf = (
        f"scale=1920:1080,zoompan=z='min(zoom+0.0004,1.04)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={frames}:s=1920x1080:fps=30,format=yuv420p"
    )
    run_cmd([
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(img_path),
        "-i", str(audio_path),
        "-vf", vf,
        "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-af", "apad=pad_dur=0.4",
        "-shortest", str(out_mp4),
    ])


def make_live_clip(webm_path: Path, audio_path: Path, out_mp4: Path, dur: float, zoom_callout: bool = False):
    if zoom_callout:
        vf = (
            "scale=1920:1080:flags=lanczos,"
            "crop=w='if(lt(t,5.2),iw/1.15,if(lt(t,9.5),iw,iw/1.14))':"
            "h='if(lt(t,5.2),ih/1.15,if(lt(t,9.5),ih,ih/1.14))':"
            "x='if(lt(t,5.2),(iw-ow)/2,if(lt(t,9.5),0,(iw-ow)*0.68))':"
            "y='if(lt(t,5.2),(ih-oh)*0.55,if(lt(t,9.5),0,(ih-oh)*0.72))',"
            "scale=1920:1080:flags=lanczos,fps=30,format=yuv420p"
        )
    else:
        vf = "scale=1920:1080:flags=lanczos,fps=30,format=yuv420p"

    run_cmd([
        "ffmpeg", "-y",
        "-ss", "0.35", "-i", str(webm_path),
        "-i", str(audio_path),
        "-vf", vf,
        "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-af", "apad=pad_dur=0.45",
        "-shortest", str(out_mp4),
    ])


def main():
    print("1) Generating neural English voiceovers via edge-tts...")
    durs = asyncio.run(generate_voiceovers())

    print("2) Rendering crisp outro card...")
    outro_png = WORK_DIR / "outro.png"
    render_outro_card(outro_png)

    print("3) Starting local HTTP server & recording live 1080p Playwright browser sessions...")
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(APP_DIR), **kwargs)
        def log_message(self, *args): pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    live_scenes = [
        ("02_feed_sponsor", act_feed_sponsor, False),
        ("03_live_scorer", act_live_scorer, False),
        ("04_photo_coach", act_photo_coach, False),
        ("05_adoption_booster", act_adoption_booster, False),
        ("06_model_economics", act_model_economics, True),
    ]

    recorded = {}
    for sid, fn, _zc in live_scenes:
        target = durs[sid] + 0.9
        print(f"   Recording live scene {sid} (target {target:.1f}s)...")
        recorded[sid] = record_scene_video(port, sid, target, fn)
    srv.shutdown()

    print("4) Encoding normalized 1080p 30fps H.264 + AAC segments...")
    seg_files = []
    intro_mp4 = WORK_DIR / "seg_01_intro.mp4"
    make_still_clip(SUB_DIR / "cover-1920x1080.png", WORK_DIR / "01_intro.mp3", intro_mp4, max(3.5, durs["01_intro"] + 0.3))
    seg_files.append(intro_mp4)

    for sid, _fn, zc in live_scenes:
        out_mp4 = WORK_DIR / f"seg_{sid}.mp4"
        make_live_clip(recorded[sid], WORK_DIR / f"{sid}.mp3", out_mp4, durs[sid] + 0.45, zoom_callout=zc)
        seg_files.append(out_mp4)

    outro_mp4 = WORK_DIR / "seg_07_outro.mp4"
    make_still_clip(outro_png, WORK_DIR / "07_outro.mp3", outro_mp4, max(3.5, durs["07_outro"] + 0.4))
    seg_files.append(outro_mp4)

    print("5) Concatenating into final submission/fursight-demo-1080p.mp4...")
    concat_txt = WORK_DIR / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_files) + "\n")
    final_mp4 = SUB_DIR / "fursight-demo-1080p.mp4"
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-r", "30", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(final_mp4),
    ])

    total_dur = probe_duration(final_mp4)
    for idx, ts in enumerate([total_dur * 0.22, total_dur * 0.56, total_dur * 0.86], start=1):
        run_cmd([
            "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(final_mp4),
            "-frames:v", "1", str(SUB_DIR / f"keyframe_{idx}.png"),
        ])

    probe_json = run_cmd([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(final_mp4),
    ])
    info = json.loads(probe_json)
    print(f"\nDONE! Final MP4: {final_mp4}")
    print(f"  Duration: {float(info['format']['duration']):.2f}s | Size: {int(info['format']['size'])/1024/1024:.2f} MB")
    for st in info["streams"]:
        print(f"  Stream {st['index']} ({st['codec_type']}): codec={st['codec_name']} "
              + (f"{st.get('width')}x{st.get('height')} @ {st.get('r_frame_rate')}" if st['codec_type']=='video' else f"{st.get('sample_rate')}Hz {st.get('channels')}ch"))


if __name__ == "__main__":
    main()
