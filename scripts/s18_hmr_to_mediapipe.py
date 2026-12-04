"""
[18단계] GVHMR 결과(SMPL-X 관절)를 MediaPipe 33관절 형식 npz로 바꾼다 (실험 H: 몸 모델 기반 추정기)

왜: MediaPipe 좌표는 깊이가 약하고 뼈 길이가 프레임마다 변한다 (실험 C: 위치 오차 126mm, 깊이 상관 0.69, 뼈 길이 변동 11%).
    GVHMR은 영상 전체를 보고 사람 몸 모델(SMPL-X)을 맞추므로 뼈 길이가 고정되고 깊이도 몸 모양의 제약을 받는다.
    같은 형식으로 바꿔 두면 기존 s2 → s6(분류기)와 s17(정답 비교)에 입력만 바꿔 넣을 수 있다.

입력: colab/gvhmr_extract.ipynb 가 구글 드라이브의 MoCap/gvhmr_out/ 에 만든 npz를 내려받아 data/gvhmr_out/ 에 둔다
        data/gvhmr_out/train/<클래스>/*.npz, test/..., test2/..., aist/*.npz
출력: s1_extract_keypoints.py 결과와 같은 형식 (data = 프레임, 관절, x, y, z, 신뢰도 / image = 화면 좌표 / fps / total_frames)
        data/raw_keypoints_hmr/<클래스>/, data/test_keypoints_hmr/<클래스>/, data/test2_keypoints_hmr/<클래스>/
        data/aist_keypoints_gvhmr/fps30/   (s17_gt_eval.py --hmr gvhmr 로 정답과 비교)
      추가로 world_global (T,33,3): 중력에 맞춘 세계 좌표 (엉덩이를 원점으로 옮기지 않은 것. 높이·이동 경로용)

좌표 맞추기
  GVHMR 카메라 좌표: x 화면 오른쪽, y 아래, z 카메라에서 멀어지는 쪽 [m]
  내 npz (MediaPipe world에서 y만 뒤집은 것): x 화면 오른쪽, y 위, z 카메라에서 멀어지는 쪽, 엉덩이 중심이 원점
  → (x, y, z)_npz = (X, −Y, Z) − 엉덩이 중심.  실험 C에서 정답을 카메라 좌표로 옮길 때와 같은 변환이다.
  --self-test 로 가짜 사람(카메라를 보고 선 자세)을 넣어 부호를 확인한다: 왼쪽 어깨 x > 0, 코 z < 0, 발목 y < 0.
  실제 변환 때는 같은 영상의 MediaPipe npz가 있으면 축마다 상관을 찍는다 (셋 다 양수여야 함).

관절 대응 (SMPL-X 이름 → MediaPipe 번호). 이름은 npz의 joint_names 로 찾는다
  코·눈·귀 0, 2, 5, 7, 8 ← nose, left_eye, right_eye, left_ear, right_ear.  눈 안쪽·바깥쪽(1, 3, 4, 6)은 눈에서 두 눈 간격의 15%씩 옮긴 점
  입꼬리 9, 10 ← left_mouth_1, right_mouth_1 (얼굴 점이 없으면 코 아래에 근사)
  어깨·팔꿈치·손목 11~16, 엉덩이·무릎·발목 23~28 ← 같은 이름의 관절
  새끼·검지·엄지 17~22 ← pinky1, index1, thumb2 (손가락 뿌리 쪽 마디)
  뒤꿈치 29, 30 ← left_heel, right_heel.  발끝 31, 32 ← left_big_toe, right_big_toe
  SMPL-X의 관절은 뼈가 꺾이는 중심이고 MediaPipe의 점과 정의가 조금 다르다 (특히 엉덩이).

프레임: GVHMR에 넣은 프레임 번호(src_frames)가 s1의 프레임 번호와 같다. 45fps 이상 영상(AIST)은 건너뛴 뒤의 순번을 쓴다 (s16과 같음).
  내 영상은 MediaPipe npz에 있는 프레임만 남긴다. GVHMR은 모든 프레임에 결과를 주지만, 프레임이 같아야 s2가 자르는 윈도우가
  원본 데이터셋과 1:1로 같아져서 '입력 좌표만 바꾼' 비교가 된다 (s6_cv.py --kick-from dataset 으로 발차기 윈도우 판정도 같게).

사용: python s18_hmr_to_mediapipe.py                # data/gvhmr_out 전부
      python s18_hmr_to_mediapipe.py --self-test    # 부호·투영 확인만
      python s18_hmr_to_mediapipe.py --src gvhmr_out_stitch --out-suffix _hmr_v3   # 다른 폴더에 저장 (기본 _hmr)
"""
import argparse
from pathlib import Path

import numpy as np

from common import DATA_DIR

DIRECT = {0: "nose", 2: "left_eye", 5: "right_eye", 7: "left_ear", 8: "right_ear",
          11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow", 14: "right_elbow", 15: "left_wrist", 16: "right_wrist",
          17: "left_pinky1", 18: "right_pinky1", 19: "left_index1", 20: "right_index1", 21: "left_thumb2", 22: "right_thumb2",
          23: "left_hip", 24: "right_hip", 25: "left_knee", 26: "right_knee", 27: "left_ankle", 28: "right_ankle",
          29: "left_heel", 30: "right_heel", 31: "left_big_toe", 32: "right_big_toe"}
SPLIT_DIR = {"train": "raw_keypoints", "test": "test_keypoints", "test2": "test2_keypoints"}
FLIP = np.array([1.0, -1.0, 1.0], np.float32)


def smplx_to_mp33(J, names):
    """J: (T, N, 3) SMPL-X 관절 → (T, 33, 3), 같은 좌표계"""
    idx = {str(n): i for i, n in enumerate(names)}
    missing = [n for n in DIRECT.values() if n not in idx]
    if missing:
        raise SystemExit(f"관절 이름이 없음: {missing}")
    out = np.zeros((len(J), 33, 3), np.float32)
    for k, n in DIRECT.items():
        out[:, k] = J[:, idx[n]]
    le, re, nose = out[:, 2], out[:, 5], out[:, 0]
    half = (le - re) / 2                                    # 오른눈 → 왼눈 방향 절반
    out[:, 1], out[:, 3] = le - 0.3 * half, le + 0.3 * half
    out[:, 4], out[:, 6] = re + 0.3 * half, re - 0.3 * half
    if "left_mouth_1" in idx and "right_mouth_1" in idx:
        out[:, 9], out[:, 10] = J[:, idx["left_mouth_1"]], J[:, idx["right_mouth_1"]]
    else:                                                   # 얼굴 점이 없으면: 눈 사이 → 코 방향으로 조금 더 내려간 곳의 양옆
        mouth = nose + 0.9 * (nose - (le + re) / 2)
        out[:, 9], out[:, 10] = mouth + 0.8 * half, mouth - 0.8 * half
    return out


def to_npz_frame(mp_cam):
    """카메라 좌표(y 아래) → 내 npz 방향: y를 뒤집고 엉덩이 중심을 원점으로"""
    q = mp_cam * FLIP
    return q - q[:, [23, 24]].mean(1, keepdims=True)


def project(mp_cam, K):
    """카메라 좌표 → 화면 (T,33,4) = x[px], y[px], 엉덩이 기준 깊이[px 단위], 신뢰도 1"""
    z = np.clip(mp_cam[..., 2], 1e-3, None)
    x = K[0, 0] * mp_cam[..., 0] / z + K[0, 2]
    y = K[1, 1] * mp_cam[..., 1] / z + K[1, 2]
    zh = z[:, [23, 24]].mean(1, keepdims=True)
    return np.stack([x, y, (z - zh) * K[0, 0] / zh, np.ones_like(x)], -1).astype(np.float32)


def to_rows(frames, seq):
    T = len(frames)
    return np.column_stack([np.repeat(frames, 33), np.tile(np.arange(33), T), seq.reshape(-1, 3), np.ones(T * 33)])


def convert(path, ref_path=None, match=False):
    """GVHMR npz 하나 → 저장할 내용(dict)과 확인용 정보.
    match=True 면 같은 영상의 MediaPipe npz에 있는 프레임만 남긴다 (윈도우가 1:1로 같아지게)"""
    z = np.load(path)
    names = z["joint_names"]
    mp_cam = smplx_to_mp33(z["joints_incam"], names)
    world = to_npz_frame(mp_cam)
    step, src_frames, src_fps = int(z["step"]), z["src_frames"], float(z["src_fps"])
    frames = src_frames // step                              # s1(step 1)·s16(step 2)의 프레임 번호와 같은 값
    total = int(np.ceil(int(z["n_src_frames"]) / step))
    fps = src_fps / step
    info = dict(frames=len(frames), fps=fps)
    use = np.ones(len(frames), bool)
    if ref_path is not None and ref_path.exists():           # 같은 영상의 MediaPipe npz와 대조
        r = np.load(ref_path, allow_pickle=True)
        fps = float(r["fps"]) if "fps" in r.files else fps
        info["ref_total"] = int(r["total_frames"]) if "total_frames" in r.files else None
        d = np.asarray(r["data"], np.float64)
        if len(d):
            ref = {}
            for f in np.unique(d[:, 0]):
                rows = d[d[:, 0] == f]
                if len(rows) == 33:
                    ref[int(f)] = rows[np.argsort(rows[:, 1]), 2:5]
            common = [i for i, f in enumerate(frames) if int(f) in ref]
            if len(common) > 10:
                a = world[common][:, 11:29]
                b = np.stack([ref[int(frames[i])] for i in common])[:, 11:29]
                info["axis_corr"] = [float(np.corrcoef(a[..., c].ravel(), b[..., c].ravel())[0, 1]) for c in range(3)]
                info["diff_mm"] = float(np.linalg.norm(a - b, axis=2).mean() * 1000)
            if match:
                use = np.isin(frames, list(ref))
                info["dropped"] = int((~use).sum())
                info["ref_only"] = int(len(set(ref) - set(frames.tolist())))
    save = dict(data=to_rows(frames[use], world[use]), image=np.full((total, 33, 4), np.nan, np.float32), fps=fps, total_frames=total,
                world_global=smplx_to_mp33(z["joints_global"], names), frames=frames, src_frames=src_frames, src_fps=src_fps,
                method="gvhmr")
    ok = frames < total
    save["image"][frames[ok]] = project(mp_cam, z["K"])[ok]
    if "measured" in z.files:                                # gvhmr_batch.py --stitch 결과: frames 와 같은 순서, 보간한 프레임 False
        save["measured"] = z["measured"][:len(frames)]
        info["interp"] = int((~save["measured"]).sum())
    return save, info


def self_test():
    """카메라를 보고 선 가짜 사람으로 부호와 투영을 확인"""
    names = sorted(set(DIRECT.values()))
    P = {n: np.zeros(3) for n in names}
    side = {"left": 1.0, "right": -1.0}                      # 카메라를 보는 사람의 왼쪽은 화면 오른쪽(+X)
    for s, sx in side.items():                               # 카메라 좌표: Y 아래, 사람은 3m 앞
        P[f"{s}_hip"] = [0.10 * sx, 0.0, 3.0]
        P[f"{s}_knee"] = [0.10 * sx, 0.45, 3.0]
        P[f"{s}_ankle"] = [0.10 * sx, 0.88, 3.0]
        P[f"{s}_heel"] = [0.10 * sx, 0.93, 3.05]
        P[f"{s}_big_toe"] = [0.10 * sx, 0.95, 2.85]
        P[f"{s}_shoulder"] = [0.18 * sx, -0.50, 3.0]
        P[f"{s}_elbow"] = [0.45 * sx, -0.50, 3.0]
        P[f"{s}_wrist"] = [0.70 * sx, -0.50, 3.0]
        for f in ("pinky1", "index1", "thumb2"):
            P[f"{s}_{f}"] = [0.78 * sx, -0.50, 3.0]
        P[f"{s}_eye"] = [0.03 * sx, -0.72, 2.90]
        P[f"{s}_ear"] = [0.07 * sx, -0.70, 3.0]
    P["nose"] = [0.0, -0.68, 2.88]
    J = np.repeat(np.asarray([P[n] for n in names], np.float32)[None], 5, 0)
    mp_cam = smplx_to_mp33(J, np.asarray(names))
    w = to_npz_frame(mp_cam)
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    img = project(mp_cam, K)
    checks = {"왼쪽 어깨 x > 0": w[0, 11, 0] > 0, "오른쪽 어깨 x < 0": w[0, 12, 0] < 0, "코 z < 0 (카메라 쪽)": w[0, 0, 2] < 0,
              "발목 y < 0": w[0, 27, 1] < 0, "코 y > 0": w[0, 0, 1] > 0, "엉덩이 중심 = 원점": np.allclose(w[0, [23, 24]].mean(0), 0, atol=1e-6),
              "왼쪽 눈 안쪽이 바깥쪽보다 코에 가까움": abs(w[0, 1, 0]) < abs(w[0, 3, 0]),
              "화면: 왼쪽 어깨가 오른쪽(x 큼)": img[0, 11, 0] > img[0, 12, 0], "화면: 발목이 아래(y 큼)": img[0, 27, 1] > img[0, 0, 1],
              "화면: 엉덩이 x = 640 ± 0.1·1000/3": np.isclose(img[0, 23, 0], 640 + 0.10 * 1000 / 3, atol=1e-3)}
    for k, v in checks.items():
        print(f"  {'통과' if v else '실패'}  {k}")
    if not all(checks.values()):
        raise SystemExit("self-test 실패")
    print("self-test 통과")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--src", default="gvhmr_out", help="data/ 아래 GVHMR 결과 폴더")
    ap.add_argument("--all-frames", action="store_true",
                    help="MediaPipe가 사람을 못 잡은 프레임도 남김 (기본은 MediaPipe npz에 있는 프레임만 → s2가 만드는 윈도우가 원본 데이터셋과 1:1로 같음)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-suffix", default="_hmr", help="저장 폴더 접미사: data/<split 폴더><접미사> (기본 _hmr, 기존 폴더를 덮어쓰지 않으려면 _hmr_v3 등)")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    data = Path(a.data_dir)
    src = data / a.src
    paths = sorted(p for p in src.rglob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not paths:
        raise SystemExit(f"GVHMR 결과가 없음: {src}  (코랩 노트북으로 만든 MoCap/gvhmr_out 을 여기에 내려받기)")
    for p in paths:
        rel = p.relative_to(src)
        split = rel.parts[0]
        if split == "aist":
            seq = p.stem.replace("_c01_", "_cAll_")
            dst = data / "aist_keypoints_gvhmr" / "fps30" / f"{seq}.npz"
            ref = data / "aist_keypoints" / "fps30" / f"{seq}.npz"
        elif split in SPLIT_DIR:
            dst = data / f"{SPLIT_DIR[split]}{a.out_suffix}" / Path(*rel.parts[1:])
            ref = data / SPLIT_DIR[split] / Path(*rel.parts[1:])
        else:
            print(f"[건너뜀] {rel}: 첫 폴더가 train/test/test2/aist 가 아님")
            continue
        save, info = convert(p, ref, match=split != "aist" and not a.all_frames)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **save)
        msg = f"[ok] {rel}: {info['frames']} frames, {info['fps']:.2f}fps"
        if info.get("ref_total") is not None and info["ref_total"] != save["total_frames"]:
            msg += f"  ⚠ MediaPipe npz의 프레임 수({info['ref_total']})와 다름({save['total_frames']})"
        if "axis_corr" in info:
            c = info["axis_corr"]
            msg += f", MediaPipe와 상관 x {c[0]:.2f} y {c[1]:.2f} z {c[2]:.2f}, 평균 거리 {info['diff_mm']:.0f}mm"
            if min(c) < 0:
                msg += "  ⚠ 축 방향 확인 필요"
        if info.get("dropped") or info.get("ref_only"):
            msg += f", MediaPipe에 없는 프레임 {info.get('dropped', 0)}개 뺌" + (f"  ⚠ GVHMR에 없는 프레임 {info['ref_only']}개" if info.get("ref_only") else "")
        if split != "aist" and not ref.exists():
            msg += "  ⚠ 같은 이름의 MediaPipe npz가 없음 (파일 이름 확인)"
        print(msg)


if __name__ == "__main__":
    main()
