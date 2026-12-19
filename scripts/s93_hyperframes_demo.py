"""
[데모, HyperFrames 판] s7_final.py의 test 타임라인으로 HyperFrames 프로젝트(HTML → 영상)를 만든다.

s8_demo_overlay.py(OpenCV로 프레임마다 그림)와 같은 내용을 HTML 장면으로 만든다.
  intro     제목과 세 클래스
  pipeline  영상 → MediaPipe 33관절 → 1초 창 → 1D-CNN → 클래스 (한 칸씩 자라는 그림)
  v01~v09   test 영상 + 지금 1초 창의 예측 패널, 영상 전체 예측 띠, 끝에 영상 판정
  outro     test 결과 (정답 영상 수와 발차기 BA, results/final 과 report_draft.md 의 숫자)

영상 소스
  기본: data/test_videos/<class>/<video>.mp4 (맥북, s0_download_sources.py로 받은 원본) 를 ffmpeg로 잘라 넣음
  --skeleton: 저장소의 test 키포인트로 뼈대 영상을 그려 넣음 (원본 영상 없이 확인용)
잘라 넣은 영상(assets/clips)에는 원본이 들어가므로 출력 폴더 demo_hf/ 는 git에 올리지 않는다.

사용: python s93_hyperframes_demo.py --tag final_cnn_raw_kimodo [--skeleton] [--max-sec 16]
그다음 demo_hf/ 에서 HyperFrames CLI로 check, render (docs/reproduce.md)
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 1920, 1080, 30
SHOW = {"front_kick": "Front kick", "roundhouse_kick": "Roundhouse kick", "tornado_kick": "Tornado kick"}
CLS = {"front_kick": "#6EA8FE", "roundhouse_kick": "#FFA94D", "tornado_kick": "#38D9A9"}
ORDER = ["front_kick", "roundhouse_kick", "tornado_kick"]
# test 결과 (results/final/*/videos.csv 의 정답 영상 수, docs/report_draft.md 4장의 test 발차기 BA)
RESULTS = [("Baseline MLP", "provided model", 3, "0.548"), ("1D-CNN", "MediaPipe joints", 6, "0.627"),
           ("1D-CNN + Kimodo", "final model, synthetic kicks added", 8, "0.646")]

BONES = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]
LEFT = {11, 13, 15, 23, 25, 27, 29, 31}

BASE_CSS = """
#root { position: absolute; inset: 0; font-family: Inter, sans-serif; color: #F2F2F0; overflow: hidden; }
.eyebrow { font-size: 22px; font-weight: 700; letter-spacing: 0.22em; color: #8C8F98; text-transform: uppercase; }
"""


# ---------------------------------------------------------------- clips
def skeleton_clip(npz, start, n, out):
    """키포인트(이미지 좌표)로 1920x1080 뼈대 영상. 몸 범위에 맞춰 크기를 정하고, 왼쪽 팔다리는 회색, 오른쪽은 흰색."""
    kp = np.load(npz)["image"][start:start + n]
    ok = kp[..., 3] > 0.3
    xy = kp[..., :2][ok]
    lo, hi = xy.min(0), xy.max(0)
    s = min(1100 / max(hi[0] - lo[0], 1), 760 / max(hi[1] - lo[1], 1))
    off = np.array([(W - s * (hi[0] - lo[0])) / 2, 210 + (760 - s * (hi[1] - lo[1])) / 2])
    floor = int(off[1] + s * (hi[1] - lo[1])) + 14
    yy = np.arange(H, dtype=np.float32)[:, None, None]
    bg = (np.array([24, 19, 17], np.float32) + np.array([16, 10, 6], np.float32) * np.clip(1 - np.abs(yy - floor) / 500, 0, 1))
    bg = np.broadcast_to(bg, (H, W, 3)).astype(np.uint8).copy()
    cv2.line(bg, (360, floor), (W - 360, floor), (52, 46, 44), 2, cv2.LINE_AA)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", str(FPS),
                           "-crf", "20", str(out)], stdin=subprocess.PIPE)
    for t in range(len(kp)):
        img = bg.copy()
        p = (kp[t, :, :2] - lo) * s + off
        v = kp[t, :, 3] > 0.3
        for a, b in BONES:
            if v[a] and v[b]:
                col = (150, 146, 140) if a in LEFT and b in LEFT else (240, 242, 242)
                cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), col, 7, cv2.LINE_AA)
        for j in range(11, 33):
            if v[j]:
                cv2.circle(img, tuple(p[j].astype(int)), 6, (255, 255, 255), -1, cv2.LINE_AA)
        if v[0]:
            cv2.circle(img, tuple(p[0].astype(int)), 22, (240, 242, 242), 4, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    return len(kp)


def video_clip(src, start, n, fps, out):
    """원본 test 영상에서 [start, start+n) 프레임을 잘라 1920x1080, 30fps, 1초마다 키프레임으로."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start / fps:.3f}", "-i", str(src), "-t", f"{n / fps:.3f}",
                    "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS}",
                    "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", str(FPS), "-crf", "18", str(out)], check=True)


# ---------------------------------------------------------------- scenes
def scene(cid, dur, css, body, js):
    return f"""<template>
  <style>{BASE_CSS}{css}</style>
  <div id="root" data-composition-id="{cid}" data-width="{W}" data-height="{H}" data-duration="{dur}">
{body}
  </div>
  <script>
    const tl = gsap.timeline({{ paused: true }});
{js}
    window.__timelines["{cid}"] = tl;
  </script>
</template>
"""


def intro(dur):
    css = """
#in-bg { position: absolute; inset: 0; background: radial-gradient(1200px 700px at 78% 18%, #17233A 0%, #0B0C10 60%); }
#in-wrap { position: absolute; left: 160px; top: 230px; width: 1600px; }
#in-title { margin-top: 26px; font-size: 128px; line-height: 1.0; font-weight: 900; letter-spacing: -0.03em; }
#in-title span { display: inline-block; }
#in-title .dim { color: #4A4D57; }
#in-sub { margin-top: 36px; font-size: 30px; color: #8C8F98; }
#in-classes { position: absolute; left: 160px; top: 760px; width: 1600px; display: flex; gap: 0; border-top: 1px solid #262830; }
.in-c { flex: 1; padding-top: 28px; }
.in-c .bar { width: 44px; height: 5px; border-radius: 3px; }
.in-c .n { margin-top: 18px; font-size: 22px; font-weight: 700; letter-spacing: 0.2em; color: #8C8F98; }
.in-c .l { margin-top: 8px; font-size: 40px; font-weight: 700; }
"""
    cols = "".join(f'<div class="in-c" id="in-c{i}"><div class="bar" style="background:{CLS[c]}"></div>'
                   f'<div class="n">CLASS {i + 1}</div><div class="l">{SHOW[c]}</div></div>' for i, c in enumerate(ORDER))
    body = f"""    <div id="in-bg"></div>
    <div id="in-main" class="clip" data-start="0" data-duration="{dur}">
      <div id="in-wrap">
        <div class="eyebrow" id="in-eye">AI &amp; Machine Learning · Final project</div>
        <div id="in-title"><span id="in-w1">Taekwondo</span> <span id="in-w2">kick</span><br><span class="dim" id="in-w3">recognition</span></div>
        <div id="in-sub">Which kick is it? A classifier that reads only body joints.</div>
      </div>
      <div id="in-classes">{cols}</div>
    </div>"""
    js = """    tl.fromTo("#in-eye", { opacity: 0.6 }, { opacity: 1, duration: 0.4, ease: "power2.out" }, 0);
    ["#in-w1", "#in-w2", "#in-w3"].forEach((s, i) => tl.fromTo(s, { opacity: 0.35, filter: "blur(6px)" },
      { opacity: 1, filter: "blur(0px)", duration: 0.25, ease: "power4.out" }, i * 0.09));
    tl.fromTo("#in-sub", { opacity: 0 }, { opacity: 1, duration: 0.5, ease: "power2.out" }, 1.0);
    tl.fromTo("#in-classes", { opacity: 0 }, { opacity: 1, duration: 0.3 }, 1.5);
    [0, 1, 2].forEach(i => tl.fromTo("#in-c" + i, { opacity: 0, y: 24 }, { opacity: 1, y: 0, duration: 0.6, ease: "expo.out" }, 1.55 + i * 0.08));
    tl.to("#in-wrap, #in-classes", { opacity: 0, filter: "blur(8px)", duration: 0.25, ease: "power3.in" }, """ + f"{dur - 0.3}" + ");\n"
    return scene("intro", dur, css, body, js)


def pipeline(dur, n_videos):
    steps = [("01", "Video", "a person kicking,<br>YouTube clip"), ("02", "MediaPipe", "33 body joints<br>in 3D, per frame"),
             ("03", "1 s window", "30 frames,<br>stride 15"), ("04", "1D-CNN", "convolution<br>over time"),
             ("05", "Kick class", "one of 3,<br>with probability")]
    css = """
#pl-bg { position: absolute; inset: 0; background: #0B0C10; }
#pl-head { position: absolute; left: 160px; top: 150px; }
#pl-h { margin-top: 20px; font-size: 64px; font-weight: 700; letter-spacing: -0.02em; }
#pl-row { position: absolute; left: 160px; top: 420px; width: 1600px; height: 260px; }
.pl-s { position: absolute; top: 0; width: 256px; height: 250px; border-radius: 18px; background: #14161C; border: 1px solid #262830; padding: 30px; box-sizing: border-box; }
.pl-s .k { font-size: 22px; font-weight: 700; letter-spacing: 0.2em; color: #8C8F98; }
.pl-s .t { margin-top: 22px; font-size: 34px; font-weight: 700; }
.pl-s .d { margin-top: 14px; font-size: 24px; line-height: 1.4; color: #8C8F98; }
#pl-s4 { border-color: #6EA8FE; }
.pl-a { position: absolute; top: 114px; height: 2px; width: 80px; background: #3A3D46; transform-origin: 0 50%; }
#pl-note { position: absolute; left: 160px; top: 790px; width: 1600px; font-size: 32px; line-height: 1.5; color: #8C8F98; }
#pl-note b { color: #F2F2F0; font-weight: 700; }
"""
    boxes = "".join(f'<div class="pl-s" id="pl-s{i}" style="left:{i * 336}px"><div class="k">{k}</div>'
                    f'<div class="t">{t}</div><div class="d">{d}</div></div>' for i, (k, t, d) in enumerate(steps))
    arrows = "".join(f'<div class="pl-a" id="pl-a{i}" style="left:{i * 336 + 256}px"></div>' for i in range(4))
    body = f"""    <div id="pl-bg"></div>
    <div id="pl-main" class="clip" data-start="0" data-duration="{dur}">
      <div id="pl-head"><div class="eyebrow">How it works</div><div id="pl-h">From video to kick class</div></div>
      <div id="pl-row">{arrows}{boxes}</div>
      <div id="pl-note">Judged only while an ankle is above <b>hip − 0.4 m</b>.<br><b>{n_videos} test videos</b>, from channels never used in training.</div>
    </div>"""
    js = """    tl.fromTo("#pl-head", { opacity: 0, filter: "blur(8px)" }, { opacity: 1, filter: "blur(0px)", duration: 0.2, ease: "power4.out" }, 0.15);
    for (let i = 0; i < 5; i++) {
      const t0 = 0.6 + i * 0.55;
      tl.fromTo("#pl-s" + i, { opacity: 0, x: -30 }, { opacity: 1, x: 0, duration: 0.55, ease: "expo.out" }, t0);
      if (i < 4) tl.fromTo("#pl-a" + i, { scaleX: 0 }, { scaleX: 1, duration: 0.35, ease: "power2.inOut" }, t0 + 0.3);
    }
    tl.fromTo("#pl-note", { opacity: 0 }, { opacity: 1, duration: 0.5, ease: "power2.out" }, 3.4);
    tl.to("#pl-head, #pl-row, #pl-note", { opacity: 0, filter: "blur(8px)", duration: 0.25, ease: "power3.in" }, """ + f"{dur - 0.3}" + ");\n"
    return scene("pipeline", dur, css, body, js)


def video_scene(cid, k, n, tl, names, start, n_frames, src_fps):
    dur = round(n_frames / src_fps, 2)
    actual, verdict = tl["actual"], tl["verdict"]
    by = {e["frame"]: e for e in tl["frames"]}
    steps = int(dur * 10)
    data = []
    for i in range(steps):
        e = by.get(start + int(round(i / 10 * src_fps)))
        data.append(None if e is None else [int(e["kick"])] + [round(x, 3) for x in e["probs"]])
    # 영상 전체 예측 띠: 0.5초 칸마다 발차기 창이면 1위 클래스 색, 아니면 회색
    segs = []
    for i in range(0, steps, 5):
        chunk = [d for d in data[i:i + 5] if d is not None and d[0]]
        col = CLS[names[int(np.argmax(np.mean([d[1:] for d in chunk], 0)))]] if chunk else "#2A2C33"
        segs.append(f'<div class="{cid}-sg" style="flex:1;background:{col}"></div>')
    ok = verdict == actual
    css = f"""
#{cid}-clip {{ position: absolute; left: 0; top: 0; width: {W}px; height: {H}px; object-fit: contain; background: #0B0C10; }}
#{cid}-scrim {{ position: absolute; inset: 0; background: linear-gradient(180deg, rgba(0,0,0,.55) 0%, rgba(0,0,0,0) 34%, rgba(0,0,0,0) 62%, rgba(0,0,0,.72) 100%); }}
#{cid}-hud {{ position: absolute; inset: 0; }}
#{cid}-card {{ position: absolute; left: 96px; top: 84px; width: 640px; height: 292px; border-radius: 22px; background: rgba(15,16,22,.80); border: 1px solid rgba(255,255,255,.07); box-sizing: border-box; padding: 30px 34px; }}
#{cid}-top {{ margin-top: 18px; height: 64px; display: flex; align-items: center; }}
#{cid}-dot {{ width: 16px; height: 16px; border-radius: 8px; margin-right: 16px; }}
#{cid}-lab {{ font-size: 46px; font-weight: 700; letter-spacing: -0.01em; flex: 1; white-space: nowrap; }}
#{cid}-pct {{ font-size: 46px; font-weight: 700; font-variant-numeric: tabular-nums; }}
.{cid}-row {{ display: flex; align-items: center; height: 40px; font-size: 24px; color: #A9ACB4; }}
.{cid}-row .nm {{ width: 230px; }}
.{cid}-row .tr {{ flex: 1; height: 8px; border-radius: 4px; background: rgba(255,255,255,.10); overflow: hidden; }}
.{cid}-row .fl {{ height: 8px; width: 100%; border-radius: 4px; transform-origin: 0 50%; }}
.{cid}-row .v {{ width: 64px; text-align: right; font-variant-numeric: tabular-nums; }}
#{cid}-id {{ position: absolute; right: 96px; top: 92px; text-align: right; }}
#{cid}-num {{ font-size: 24px; font-weight: 700; letter-spacing: 0.22em; color: #F2F2F0; }}
#{cid}-gt {{ margin-top: 12px; font-size: 30px; color: #8C8F98; }}
#{cid}-gt b {{ color: {CLS[actual]}; font-weight: 700; }}
#{cid}-strip {{ position: absolute; left: 96px; right: 96px; bottom: 76px; height: 10px; display: flex; gap: 3px; }}
#{cid}-strip-l {{ position: absolute; left: 96px; bottom: 100px; font-size: 22px; font-weight: 700; letter-spacing: 0.2em; color: #8C8F98; }}
#{cid}-head {{ position: absolute; left: 96px; bottom: 64px; width: 3px; height: 34px; background: #F2F2F0; border-radius: 2px; }}
#{cid}-stamp {{ position: absolute; left: 96px; bottom: 150px; width: 720px; }}
#{cid}-sv {{ margin-top: 12px; display: flex; align-items: center; gap: 24px; }}
#{cid}-sv .c {{ font-size: 64px; font-weight: 900; letter-spacing: -0.02em; color: {CLS[verdict]}; }}
#{cid}-pill {{ padding: 8px 18px; border-radius: 22px; font-size: 24px; font-weight: 700; letter-spacing: 0.16em;
  color: {'#4ADE80' if ok else '#F87171'}; border: 2px solid {'#4ADE80' if ok else '#F87171'}; background: {'rgba(74,222,128,.12)' if ok else 'rgba(248,113,113,.12)'}; }}
#{cid}-why {{ margin-top: 10px; font-size: 30px; color: #C9CBD1; }}
"""
    rows = "".join(f'<div class="{cid}-row"><div class="nm">{SHOW[c]}</div><div class="tr"><div class="fl" id="{cid}-f{i}" style="background:{CLS[c]}"></div></div>'
                   f'<div class="v" id="{cid}-v{i}">0</div></div>' for i, c in enumerate(names))
    why = "" if ok else f'<div id="{cid}-why">Ground truth is {SHOW[actual]}.</div>'
    body = f"""    <video id="{cid}-clip" class="clip" data-start="0" data-duration="{dur}" muted playsinline src="assets/clips/{cid}.mp4"></video>
    <div id="{cid}-hud" class="clip" data-start="0" data-duration="{dur}">
      <div id="{cid}-scrim"></div>
      <div id="{cid}-card">
        <div class="eyebrow">Model · current 1 s window</div>
        <div id="{cid}-top"><div id="{cid}-dot"></div><div id="{cid}-lab">–</div><div id="{cid}-pct"></div></div>
        {rows}
      </div>
      <div id="{cid}-id"><div id="{cid}-num">TEST {k:02d} / {n:02d}</div><div id="{cid}-gt">Ground truth · <b>{SHOW[actual]}</b></div></div>
      <div id="{cid}-strip-l">Prediction over the clip</div>
      <div id="{cid}-strip">{''.join(segs)}</div>
      <div id="{cid}-head"></div>
    </div>
    <div id="{cid}-stamp" class="clip" data-start="{max(0.0, dur - 2.6):.2f}" data-duration="{min(dur, 2.6):.2f}">
      <div id="{cid}-sin">
        <div class="eyebrow">Video verdict</div>
        <div id="{cid}-sv"><div class="c">{SHOW[verdict]}</div><div id="{cid}-pill">{'CORRECT' if ok else 'WRONG'}</div></div>
        {why}
      </div>
    </div>"""
    js = f"""    const D = {json.dumps(data)};
    const NAMES = {json.dumps([SHOW[c] for c in names])}, COL = {json.dumps([CLS[c] for c in names])};
    const q = s => document.querySelector("#{cid}-" + s);
    const lab = q("lab"), pct = q("pct"), dot = q("dot"), head = q("head");
    const fl = [0, 1, 2].map(i => q("f" + i)), vv = [0, 1, 2].map(i => q("v" + i));
    const track = {W - 192 - 3};
    function render(t) {{
      const d = D[Math.min(D.length - 1, Math.max(0, Math.floor(t * 10)))];
      head.style.transform = "translateX(" + (track * Math.min(1, t / {dur})).toFixed(1) + "px)";
      if (!d) {{ lab.textContent = "Not judged"; lab.style.color = "#8C8F98"; pct.textContent = ""; dot.style.background = "transparent";
        fl.forEach(f => f.style.transform = "scaleX(0)"); vv.forEach(v => v.textContent = ""); return; }}
      const p = d.slice(1), top = p.indexOf(Math.max(...p));
      if (d[0]) {{ lab.textContent = NAMES[top]; lab.style.color = "#F2F2F0"; pct.textContent = Math.round(p[top] * 100) + "%"; pct.style.color = COL[top]; dot.style.background = COL[top]; }}
      else {{ lab.textContent = "Standing · not judged"; lab.style.color = "#6B6E78"; pct.textContent = ""; dot.style.background = "#3A3D46"; }}
      p.forEach((x, i) => {{ fl[i].style.transform = "scaleX(" + x.toFixed(3) + ")"; fl[i].style.opacity = d[0] ? 1 : 0.3; vv[i].textContent = Math.round(x * 100); }});
    }}
    const clock = {{ t: 0 }};
    tl.to(clock, {{ t: {dur}, duration: {dur}, ease: "none", onUpdate: () => render(clock.t) }}, 0);
    render(0);
    tl.fromTo("#{cid}-card", {{ opacity: 0, y: -16 }}, {{ opacity: 1, y: 0, duration: 0.5, ease: "expo.out" }}, 0.15);
    tl.fromTo("#{cid}-id", {{ opacity: 0 }}, {{ opacity: 1, duration: 0.4, ease: "power2.out" }}, 0.25);
    tl.fromTo("#{cid}-sin", {{ opacity: 0, x: -40, filter: "blur(10px)" }}, {{ opacity: 1, x: 0, filter: "blur(0px)", duration: 0.5, ease: "expo.out" }}, {max(0.0, dur - 2.6) + 0.05:.2f});
    tl.fromTo("#{cid}-pill", {{ opacity: 0, scale: 0.8 }}, {{ opacity: 1, scale: 1, duration: 0.4, ease: "back.out(1.6)" }}, {max(0.0, dur - 2.6) + 0.35:.2f});
"""
    return scene(cid, dur, css, body, js), dur


def outro(dur):
    css = """
#ou-bg { position: absolute; inset: 0; background: radial-gradient(1200px 700px at 22% 30%, #13261E 0%, #0B0C10 60%); }
#ou-l { position: absolute; left: 160px; top: 200px; width: 700px; }
#ou-big { margin-top: 16px; font-size: 220px; line-height: 1; font-weight: 900; letter-spacing: -0.04em; }
#ou-big span { color: #4A4D57; }
#ou-cap { margin-top: 18px; font-size: 30px; color: #8C8F98; }
#ou-t { position: absolute; left: 980px; top: 232px; width: 780px; }
.ou-r { display: flex; align-items: baseline; padding: 26px 0; border-bottom: 1px solid #262830; }
.ou-r .m { flex: 1; font-size: 32px; font-weight: 700; }
.ou-r .m small { display: block; margin-top: 6px; font-size: 24px; font-weight: 400; color: #8C8F98; }
.ou-r .n { width: 120px; text-align: right; font-size: 40px; font-weight: 700; font-variant-numeric: tabular-nums; }
.ou-r .b { width: 150px; text-align: right; font-size: 28px; color: #8C8F98; font-variant-numeric: tabular-nums; }
#ou-r2 .m, #ou-r2 .n { color: #4ADE80; }
#ou-hd { display: flex; font-size: 22px; font-weight: 700; letter-spacing: 0.2em; color: #8C8F98; padding-bottom: 8px; }
#ou-hd .m { flex: 1; } #ou-hd .n { width: 120px; text-align: right; } #ou-hd .b { width: 150px; text-align: right; }
#ou-foot { position: absolute; left: 160px; top: 850px; width: 1600px; font-size: 30px; color: #8C8F98; }
"""
    rows = "".join(f'<div class="ou-r" id="ou-r{i}"><div class="m">{m}<small>{s}</small></div><div class="n">{v}/9</div><div class="b">{b}</div></div>'
                   for i, (m, s, v, b) in enumerate(RESULTS))
    body = f"""    <div id="ou-bg"></div>
    <div id="ou-main" class="clip" data-start="0" data-duration="{dur}">
      <div id="ou-l"><div class="eyebrow">Test result · final model</div><div id="ou-big">8<span>/9</span></div>
        <div id="ou-cap">test videos classified correctly</div></div>
      <div id="ou-t"><div id="ou-hd"><div class="m">MODEL</div><div class="n">VIDEOS</div><div class="b">KICK BA</div></div>{rows}</div>
      <div id="ou-foot">The one miss: a short left-foot roundhouse kick, read as a tornado kick by all three models.</div>
    </div>"""
    js = """    tl.fromTo("#ou-l", { opacity: 0, filter: "blur(10px)" }, { opacity: 1, filter: "blur(0px)", duration: 0.25, ease: "power4.out" }, 0.2);
    tl.fromTo("#ou-hd", { opacity: 0 }, { opacity: 1, duration: 0.3 }, 0.7);
    [0, 1, 2].forEach(i => tl.fromTo("#ou-r" + i, { opacity: 0, y: 20 }, { opacity: 1, y: 0, duration: 0.6, ease: "expo.out" }, 0.8 + i * 0.12));
    tl.fromTo("#ou-foot", { opacity: 0 }, { opacity: 1, duration: 0.5 }, 1.8);
"""
    return scene("outro", dur, css, body, js)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final_cnn_raw_kimodo")
    ap.add_argument("--skeleton", action="store_true")
    ap.add_argument("--max-sec", type=float, default=16.0)
    ap.add_argument("--out", default=str(ROOT / "demo_hf"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "compositions").mkdir(parents=True, exist_ok=True)
    (out / "assets" / "clips").mkdir(parents=True, exist_ok=True)
    tls = sorted((ROOT / "results" / "final" / a.tag / "timeline").glob("*.json"))
    tls = [json.load(open(p)) for p in tls]
    tls.sort(key=lambda t: (ORDER.index(t["actual"]), t["video"]))
    names = tls[0]["names"]
    hosts = [("intro", 5.0), ("pipeline", 10.0)]
    (out / "compositions" / "intro.html").write_text(intro(5.0))
    (out / "compositions" / "pipeline.html").write_text(pipeline(10.0, len(tls)))
    for k, tl in enumerate(tls, 1):
        cid = f"v{k:02d}"
        kp = ROOT / "data" / "test_keypoints" / tl["actual"] / f"{tl['video']}.npz"
        src_fps = float(np.load(kp)["fps"]) if kp.exists() else 30.0
        kicks = [e["frame"] for e in tl["frames"] if e["kick"]]
        # 발차기 2초 전부터 시작하는 후보 중, 관절이 25개 이상 잡힌 발차기 프레임이 가장 많이 들어가는 구간을 쓴다.
        # (첫 발차기부터 자르면 AL09처럼 앞부분이 하체 클로즈업이라 사람이 거의 안 잡히는 영상이 있다)
        vis = (np.load(kp)["image"][:, :, 3] > 0.3).sum(1) >= 25 if kp.exists() else None
        win = int(a.max_sec * src_fps)
        cands = sorted({max(0, f - int(2 * src_fps)) for f in kicks}) or [0]
        good = [f for f in kicks if vis is None or (f < len(vis) and vis[f])]
        start = max(cands, key=lambda s: (sum(s <= f < s + win for f in good), -s))
        n = int(a.max_sec * src_fps)
        if a.skeleton:
            n = skeleton_clip(kp, start, n, out / "assets" / "clips" / f"{cid}.mp4")
            src_fps = FPS   # 뼈대 영상은 키포인트 한 프레임 = 출력 한 프레임
        else:
            src = ROOT / "data" / "test_videos" / tl["actual"] / f"{tl['video']}.mp4"
            if not src.exists():
                raise SystemExit(f"원본 영상 없음: {src} (s0_download_sources.py 먼저, 또는 --skeleton)")
            cap = cv2.VideoCapture(str(src))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            src_fps = cap.get(cv2.CAP_PROP_FPS) or src_fps
            cap.release()
            n = min(n, total - start)
            video_clip(src, start, n, src_fps, out / "assets" / "clips" / f"{cid}.mp4")
        html, dur = video_scene(cid, k, len(tls), tl, names, start, n, src_fps)
        (out / "compositions" / f"{cid}.html").write_text(html)
        hosts.append((cid, dur))
        print(f"[ok] {cid} {tl['video']}: {dur:.1f}s, 판정 {tl['verdict']} (정답 {tl['actual']})")
    (out / "compositions" / "outro.html").write_text(outro(7.0))
    hosts.append(("outro", 7.0))
    t, tags = 0.0, []
    for cid, d in hosts:
        tags.append(f'      <div id="{cid}" data-composition-id="{cid}" data-composition-src="compositions/{cid}.html" '
                    f'data-start="{t:.2f}" data-duration="{d:.2f}" data-track-index="1" data-track-kind="graphics" '
                    f'data-width="{W}" data-height="{H}"></div>')
        t += d
    (out / "index.html").write_text(f"""<!doctype html>
<html>
  <head><meta charset="utf-8"><script src="https://cdn.jsdelivr.net/npm/gsap@3.12.5/dist/gsap.min.js"></script><style>html, body {{ margin: 0; background: #0B0C10; }}</style></head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="{t:.2f}" data-width="{W}" data-height="{H}">
{chr(10).join(tags)}
    </div>
    <script>
      window.__timelines["main"] = gsap.timeline({{ paused: true }});
    </script>
  </body>
</html>
""")
    print(f"→ {out}  (약 {t:.0f}초)")


if __name__ == "__main__":
    main()
