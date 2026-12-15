"""
[60단계] GEM-X에 넣을 사람 상자를 직접 고른다: 검출, 추적, MediaPipe로 고르기, 빈 구간 잇기 (docs/mocap/mocap_gemx_select.md)

GEM-X(motion-video)는 사람 상자를 자기 YOLOX 검출기와 ByteTrack으로 만들고, 화면 넓이 합이 가장 큰 트랙을 쓴다.
여러 사람이 나오는 영상에서는 MediaPipe가 잡은 사람과 다른 사람을 잡을 수 있어서, 이 스크립트가 상자 시퀀스를 대신 만든다.
만든 상자는 colab/gemx_batch.py --boxes-from <out> 으로 GEM-X에 넣는다.

이 파일은 MIT 라이선스로 새로 쓴 것이다. colab/gvhmr_batch.py(GVHMR 파생, 비상업 라이선스)의 코드는 쓰지 않았고,
그 파일 설명에 적힌 규칙(MediaPipe 겹침으로 트랙 고르기, 빈 구간을 겹치지 않는 다른 트랙으로 잇기)만 따라 새로 구현했다.
쓰는 부품 (모두 GEM-X 저장소 안, Apache-2.0):
  gem.common.detectors.yolox.YOLOXONNX   ONNX YOLOX 사람 검출 (가중치는 --detector 로 지정. COCO: Megvii YOLOX-X, Apache-2.0)
  gem.common.detectors.bytetrack.ByteTracker  ByteTrack 방식 IoU 추적 (NVIDIA가 새로 쓴 구현, 파일 설명에 MIT)
  gem.inference.video.normalize_video, VideoFrames  GEM-X가 보는 것과 같은 30fps 프레임
아래 고르기·잇기·채우기 함수는 numpy만 쓰므로 GPU·GEM-X 없이 tests/test_person_track.py로 시험할 수 있다.

규칙
  mp 겹침 점수: 프레임마다 MediaPipe 2D 몸 12관절(어깨·팔꿈치·손목·엉덩이·무릎·발목) 중 트랙 상자(가로세로 10% 넓힘,
    양쪽 5%씩) 안에 든 관절 수 / 12. MediaPipe가 사람을 못 잡은 프레임(관절 좌표가 모두 0)은 0.
  고르기 (--rule mp): 트랙마다 나온 프레임의 겹침 점수를 모두 더해 가장 큰 트랙. 같으면 넓이 합이 큰 트랙.
  고르기 (--rule area): GEM-X 기본 규칙. 화면 넓이 합이 가장 큰 트랙.
  잇기 (--stitch): 고른 트랙이 없는 프레임 구간(앞뒤 끝 포함)마다, 그 구간에 나오고 고른 트랙과 같은 프레임에 한 번도
    같이 나오지 않는 트랙을 후보로 한다. 아직 못 채운 프레임 중 후보가 나온 프레임에서 겹침 점수 합(점수)과
    점수 / 그 프레임 수(겹침 비율)를 구하고, 점수가 가장 큰 후보부터 겹침 비율이 --min-ratio(0.5) 이상이면 그 프레임을
    그 후보 상자로 채운다. 기준에 못 미친 후보는 버리고, 남은 프레임이 있으면 남은 후보로 되풀이한다.
  채우기: 그래도 상자가 없는 프레임은 GEM-X 기본과 같이 앞은 첫 상자, 뒤는 마지막 상자로, 가운데는 직선 보간하고
    화면 안으로 자른다. 다듬기(5프레임 이동 평균)와 정사각 자르기(1.2배)는 GEM-X가 하던 대로 gemx_batch 쪽에서 한다.
출력: <out>/<영상 상대 경로>.npz
  boxes_xyxy (T,4)  다시 쓴 30fps 영상의 프레임마다 상자 [px]
  observed (T,)     보간이 아닌 프레임 (고른 트랙 또는 이은 트랙)
  source (T,)       0 보간, 1 고른 트랙, 2 이은 트랙
  track_id (T,)     그 프레임 상자의 트랙 번호 (보간은 -1)
  src_frames (T,)   원본 영상 프레임 번호 (gemx_batch의 rewrite_video와 같음), rule, detector
  <out>/person_track.csv  영상마다 트랙 수, area 트랙, 고른 트랙, 겹침 비율, 이은 프레임, 보간 프레임, 시간
사용 (GEM-X 저장소 폴더에서, GEM-X 가상환경으로):
  python ../ActionRecognition-Final/scripts/s60_person_track.py --videos <영상 폴더> --out <상자 폴더> --mp aist \
         --detector C:/3DMoCap/yolox_coco/yolox_x.onnx --rule mp --stitch
  --mp aist  : <data>/aist_keypoints/fps30/<시퀀스 cAll>.npz 의 MediaPipe (src_frames로 맞춤)
  --mp kicks : --recursive 와 같이. <videos>/<split>/<클래스>/<영상>.mp4 → <data>/<split>_keypoints/<클래스>/<영상>.npz
  --mp dir --mp-dir <폴더> : <폴더>/<영상 상대 경로>.npz 의 MediaPipe (mocap/run.py가 쓴다. src_frames가 있으면 그것으로 맞춤)
  --area-out <폴더> : 같은 검출·추적에서 GEM-X 기본 규칙(area, 잇기 없음) 상자도 이 폴더에 저장한다 (검출을 두 번 하지 않으려고)
  --check-gemx : --rule area 일 때 GEM-X의 detect_track이 같은 프레임에서 고른 상자와 같은지 확인해 csv에 적는다
빠르게 돌리기 (docs/mocap/mocap_person_speed.md, 기본값은 예전과 같다)
  --providers cuda : 같은 ONNX 검출기를 onnxruntime CUDAExecutionProvider로 연다 (기본 cpu). onnxruntime-gpu가 필요하다.
                     torch cu128과 같은 CUDA 12 빌드(onnxruntime-gpu 1.23.2)로 시험했다. 최신 1.32는 CUDA 13이 필요해 켜지지 않았다.
  --prefetch K     : 프레임 읽기와 검출 전처리를 별도 스레드에서 K장 앞서 해 둔다 (기본 0 = 끔). 계산은 같아서 결과가 같다.
"""
import argparse
import csv
import importlib.util
import queue
import shutil
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BODY12 = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
SPLIT_DIR = {"train": "raw_keypoints", "test": "test_keypoints", "test2": "test2_keypoints"}


# ---------- GPU·GEM-X 없이 돌아가는 부분 ----------

def overlap_scores(boxes, mp2d, enlarge=0.1):
    """boxes (n,4) xyxy, mp2d (n,33,2) 같은 프레임의 MediaPipe 화면 좌표 → (n,) 몸 12관절 중 상자 안 비율"""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    pts = np.asarray(mp2d, np.float64)[:, BODY12, :2]
    valid = np.isfinite(pts).all(-1) & (np.abs(pts).sum(-1) > 0)
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    x1, x2 = boxes[:, 0] - w * enlarge / 2, boxes[:, 2] + w * enlarge / 2
    y1, y2 = boxes[:, 1] - h * enlarge / 2, boxes[:, 3] + h * enlarge / 2
    inside = (pts[..., 0] >= x1[:, None]) & (pts[..., 0] <= x2[:, None]) & (pts[..., 1] >= y1[:, None]) & (pts[..., 1] <= y2[:, None])
    return (inside & valid).sum(1) / len(BODY12)


def build_tracks(per_frame):
    """per_frame: 프레임마다 [(box, tid, score), ...] → {tid: {"frames": (n,), "boxes": (n,4)}}"""
    tr = {}
    for t, rows in enumerate(per_frame):
        for box, tid, _ in rows:
            d = tr.setdefault(int(tid), {"frames": [], "boxes": []})
            d["frames"].append(t)
            d["boxes"].append(np.asarray(box, np.float64))
    return {k: {"frames": np.asarray(v["frames"], int), "boxes": np.asarray(v["boxes"]).reshape(-1, 4)} for k, v in tr.items()}


def area_of(track):
    b = track["boxes"]
    return float((np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)).sum())


def area_track(tracks):
    """GEM-X 기본: 화면 넓이 합이 가장 큰 트랙"""
    return max(tracks, key=lambda k: area_of(tracks[k]))


def mp_score(track, mp2d, frames=None):
    """트랙이 나온 프레임(또는 그중 frames에 든 것)의 겹침 점수 합과 그 프레임 수"""
    f, b = track["frames"], track["boxes"]
    if frames is not None:
        keep = np.isin(f, list(frames))
        f, b = f[keep], b[keep]
    if len(f) == 0:
        return 0.0, 0
    return float(overlap_scores(b, mp2d[f]).sum()), int(len(f))


def select_track(tracks, mp2d, rule="mp"):
    if rule == "area":
        return area_track(tracks)
    return max(tracks, key=lambda k: (mp_score(tracks[k], mp2d)[0], area_of(tracks[k])))


def gaps_of(mask):
    """mask (T,) bool에서 False가 이어진 구간 [(a, b)] (b 포함)"""
    out, t, T = [], 0, len(mask)
    while t < T:
        if not mask[t]:
            s = t
            while t < T and not mask[t]:
                t += 1
            out.append((s, t - 1))
        else:
            t += 1
    return out


def assemble(tracks, sel, T, mp2d=None, stitch=False, min_ratio=0.5):
    """고른 트랙의 상자를 놓고, stitch면 빈 구간을 다른 트랙으로 잇는다.
    반환: boxes (T,4, 없는 프레임 nan), source (T,) 0/1/2, track_id (T,), log(dict)"""
    boxes = np.full((T, 4), np.nan)
    source = np.zeros(T, np.int8)
    tid = np.full(T, -1, np.int32)
    s = tracks[sel]
    boxes[s["frames"]], source[s["frames"]], tid[s["frames"]] = s["boxes"], 1, sel
    log = {"gaps": 0, "stitched": [], "rejected": []}
    if not stitch:
        return boxes, source, tid, log
    sel_frames = set(s["frames"].tolist())
    cands = [k for k in tracks if k != sel and not sel_frames.intersection(tracks[k]["frames"].tolist())]
    for a, b in gaps_of(source > 0):
        log["gaps"] += 1
        remaining = set(range(a, b + 1))
        tried = set()
        while remaining:
            scored = []
            for k in cands:
                if k in tried:
                    continue
                sc, n = mp_score(tracks[k], mp2d, remaining)
                if n:
                    scored.append((sc, n, k))
            if not scored:
                break
            sc, n, k = max(scored)
            tried.add(k)
            ratio = sc / n
            if ratio >= min_ratio:
                tr = tracks[k]
                keep = np.isin(tr["frames"], list(remaining))
                f = tr["frames"][keep]
                boxes[f], source[f], tid[f] = tr["boxes"][keep], 2, k
                remaining -= set(f.tolist())
                log["stitched"].append((int(k), a, b, int(n), round(ratio, 3)))
            else:
                log["rejected"].append((int(k), a, b, int(n), round(ratio, 3)))
    return boxes, source, tid, log


def fill_boxes(boxes, width=None, height=None):
    """상자가 없는 프레임을 채운다: 앞은 첫 상자, 뒤는 마지막 상자, 가운데는 직선 보간. 화면 안으로 자른다."""
    out = np.asarray(boxes, np.float64).copy()
    have = np.isfinite(out).all(1)
    idx = np.flatnonzero(have)
    if len(idx) == 0:
        raise ValueError("상자가 하나도 없음")
    t = np.arange(len(out))
    for c in range(4):
        out[:, c] = np.interp(t, idx, out[idx, c])                # 양 끝은 np.interp가 끝값으로 채움
    if width is not None:
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width - 1)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height - 1)
    return out.astype(np.float32)


def mp_for_clip(mp_npz, src_frames, step):
    """MediaPipe npz를 다시 쓴 영상의 프레임 순서에 맞춘 (T,33,2). 없는 프레임은 0."""
    z = np.load(mp_npz, allow_pickle=True)
    img = np.asarray(z["image"], np.float64)[..., :2]
    out = np.zeros((len(src_frames), 33, 2))
    if "src_frames" in z.files:                                   # AIST: MediaPipe가 쓴 원본 프레임 번호가 있음
        row = {int(f): i for i, f in enumerate(z["src_frames"])}
        idx = [row.get(int(f), -1) for f in src_frames]
    else:                                                          # 발차기: 영상 프레임 = MediaPipe 프레임
        idx = [int(f) // int(step) for f in src_frames]
    for i, j in enumerate(idx):
        if 0 <= j < len(img):
            out[i] = img[j]
    return np.nan_to_num(out)


# ---------- GEM-X 가상환경에서만 ----------

def load_gemx_batch():
    spec = importlib.util.spec_from_file_location("gemx_batch", REPO / "colab" / "gemx_batch.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def clip_frames(clip, work, n):
    """GEM-X와 같은 프레임: 60초 이하면 normalize_video를 거친 영상, 넘으면 다시 쓴 30fps 영상을 그대로 읽는다."""
    from gem.inference.video import VideoFrames, normalize_video
    if n <= 60 * 30:
        norm = work / "norm.mp4"
        normalize_video(clip, norm)
        return VideoFrames(norm), "normalized"
    return VideoFrames(clip), "rewritten"


def detect_track_all(frames, detector, prefetch=0):
    """프레임마다 YOLOX 검출 → ByteTracker. prefetch > 0이면 읽기와 전처리를 다른 스레드에서 미리 한다.
    YOLOXONNX.detect와 같은 순서(_preprocess → float32 NCHW → sess.run → _postprocess)로 계산하므로 결과가 같다."""
    from gem.common.detectors.bytetrack import ByteTracker
    tracker = ByteTracker()
    per_frame = []

    def track(boxes, scores):
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        scores = np.asarray(scores, np.float32)
        ok = (boxes[:, 2:] >= boxes[:, :2]).all(-1)
        per_frame.append(tracker.update(boxes[ok], scores[ok]))

    if prefetch <= 0:
        for i in range(len(frames)):
            track(*detector.detect(frames[i][..., ::-1].copy()))
        return per_frame

    q = queue.Queue(maxsize=prefetch)
    stop = threading.Event()

    def reader():
        try:
            for i in range(len(frames)):
                padded, ratio = detector._preprocess(frames[i][..., ::-1].copy())
                item = (padded.transpose(2, 0, 1)[None].astype(np.float32), ratio)
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
        except BaseException as e:              # 읽기 오류는 주 스레드에서 다시 낸다
            q.put(e)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    name = detector.sess.get_inputs()[0].name
    try:
        for _ in range(len(frames)):
            item = q.get()
            if isinstance(item, BaseException):
                raise item
            inp, ratio = item
            track(*detector._postprocess(detector.sess.run(None, {name: inp})[0], ratio))
    finally:
        stop.set()
        th.join()
    return per_frame


def mp_path(data, kind, rel, mp_dir=None):
    if kind == "dir":                                              # mocap/run.py: <mp-dir>/<영상 상대 경로>.npz
        return Path(mp_dir) / rel.with_suffix(".npz")
    if kind == "aist":
        return data / "aist_keypoints" / "fps30" / (rel.stem.replace("_c01_", "_cAll_") + ".npz")
    split, cls = rel.parts[0], rel.parts[1]
    return data / SPLIT_DIR[split] / cls / (rel.stem + ".npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mp", choices=["aist", "kicks", "dir"], required=True)
    ap.add_argument("--mp-dir", default=None, help="--mp dir 일 때 MediaPipe npz 폴더 (영상과 같은 상대 경로, 확장자만 .npz)")
    ap.add_argument("--data", default=str(REPO / "data"))
    ap.add_argument("--detector", required=True, help="YOLOX ONNX 파일")
    ap.add_argument("--rule", choices=["mp", "area"], default="mp")
    ap.add_argument("--stitch", action="store_true")
    ap.add_argument("--min-ratio", type=float, default=0.5)
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--work", default="person_track_work")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check-gemx", action="store_true")
    ap.add_argument("--area-out", default=None)
    ap.add_argument("--providers", default="cpu", help="cpu (기본, 예전과 같음) 또는 cuda / cuda:N")
    ap.add_argument("--prefetch", type=int, default=0, help="읽기·전처리를 미리 할 프레임 수 (0 = 끔, 예전과 같음)")
    a = ap.parse_args()

    if a.providers != "cpu":
        import torch  # noqa: F401  onnxruntime-gpu가 torch에 든 CUDA 12·cuDNN 9 DLL을 쓰도록 먼저 불러 둔다

    from gem.common.detectors.yolox import YOLOXONNX
    gb = load_gemx_batch()
    vroot, out, work, data = Path(a.videos), Path(a.out), Path(a.work), Path(a.data)
    vids = sorted(vroot.rglob("*.mp4") if a.recursive else vroot.glob("*.mp4"))
    if a.only:
        vids = [v for v in vids if a.only in v.name]
    vids = [v for v in vids if not any(k in v.name for k in a.skip)]
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "person_track.csv"
    cols = ["video", "frames", "frame_source", "n_tracks", "area_tid", "sel_tid", "changed", "sel_ratio", "area_ratio",
            "sel_frames", "stitched_frames", "stitched", "rejected", "interp_frames", "mp_frames", "detect_sec", "detector", "rule",
            "gemx_check_max_px", "providers", "prefetch", "video_sec"]
    new = not log_path.exists()
    fh = open(log_path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=cols)
    if new:
        w.writeheader()
    detector = YOLOXONNX(a.detector, device=a.providers)
    print(f"검출기 {Path(a.detector).name}: {detector.execution_providers[0]}, prefetch {a.prefetch}", flush=True)
    for v in vids:
        rel = v.relative_to(vroot)
        dst = out / rel.with_suffix(".npz")
        if dst.exists() and not a.overwrite:
            print(f"[skip] {rel}")
            continue
        t_video = time.time()
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        clip = work / "clip.mp4"
        src_frames, fps, n_src, step, size = gb.rewrite_video(v, clip)
        T = len(src_frames)
        mpf = mp_path(data, a.mp, rel, a.mp_dir)
        mp2d = mp_for_clip(mpf, src_frames, step) if mpf.exists() else np.zeros((T, 33, 2))
        frames, how = clip_frames(clip, work, T)
        if len(frames) != T:
            raise SystemExit(f"{rel}: 프레임 {len(frames)}개, 다시 쓴 영상 {T}개")
        t0 = time.time()
        per_frame = detect_track_all(frames, detector, a.prefetch)
        sec = time.time() - t0
        if not any(per_frame):
            print(f"[실패] {rel}: 사람 트랙 없음")
            frames.close()
            continue
        tracks = build_tracks(per_frame)
        area_tid = area_track(tracks)
        sel = select_track(tracks, mp2d, a.rule)
        boxes, source, tid, lg = assemble(tracks, sel, T, mp2d, a.stitch, a.min_ratio)
        filled = fill_boxes(boxes, size[0], size[1])
        check = ""
        if a.check_gemx:                                                       # GEM-X detect_track과 같은 상자인지
            from gem.common.detectors.tracks import detect_track
            ref = detect_track(frames, detector)
            check = round(float(np.abs(ref.boxes_xyxy - filled).max()), 4)
        frames.close()
        if a.area_out:
            ab, asrc, atid, _ = assemble(tracks, area_tid, T)
            adst = Path(a.area_out) / rel.with_suffix(".npz")
            adst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(adst, boxes_xyxy=fill_boxes(ab, size[0], size[1]), observed=asrc > 0, source=asrc, track_id=atid,
                                src_frames=src_frames, rule="area", detector=Path(a.detector).name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, boxes_xyxy=filled, observed=source > 0, source=source, track_id=tid, src_frames=src_frames,
                            rule=a.rule + ("+stitch" if a.stitch else ""), detector=Path(a.detector).name)
        sr, sn = mp_score(tracks[sel], mp2d)
        ar, an = mp_score(tracks[area_tid], mp2d)
        row = dict(video=str(rel), frames=T, frame_source=how, n_tracks=len(tracks), area_tid=area_tid, sel_tid=sel,
                   changed=int(sel != area_tid), sel_ratio=round(sr / max(sn, 1), 3), area_ratio=round(ar / max(an, 1), 3),
                   sel_frames=int((source == 1).sum()), stitched_frames=int((source == 2).sum()),
                   stitched=";".join(f"{k}:{a0}-{b0}:{n}:{r}" for k, a0, b0, n, r in lg["stitched"]),
                   rejected=";".join(f"{k}:{a0}-{b0}:{n}:{r}" for k, a0, b0, n, r in lg["rejected"]),
                   interp_frames=int((source == 0).sum()), mp_frames=int((np.abs(mp2d).sum((1, 2)) > 0).sum()),
                   detect_sec=round(sec, 1), detector=Path(a.detector).name, rule=a.rule + ("+stitch" if a.stitch else ""),
                   gemx_check_max_px=check, providers=detector.execution_providers[0], prefetch=a.prefetch,
                   video_sec=round(time.time() - t_video, 1))
        w.writerow(row)
        fh.flush()
        print(f"[ok] {rel}: {T}f, 트랙 {len(tracks)}개, area {area_tid} → 고른 {sel}, 이음 {row['stitched_frames']}f, "
              f"보간 {row['interp_frames']}f, {sec:.0f}s {('check ' + str(check)) if check != '' else ''}", flush=True)
    fh.close()
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
