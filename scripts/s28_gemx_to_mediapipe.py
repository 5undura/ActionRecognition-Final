"""
[28단계] GEM-X 결과(SOMA 77관절)를 MediaPipe 33관절 npz로 바꾼다 (docs/mocap/mocap_gemx.md)

s18_hmr_to_mediapipe.py가 GVHMR(SMPL-X)에 하는 일과 같다. 출력 형식도 s18과 같아서 s17이 --hmr gemx로 그대로 읽는다.
  관절 대응: k2_kimodo_to_mediapipe.py의 soma_to_mp33를 그대로 쓴다 (어깨 Arm, 팔꿈치 ForeArm, 손목 Hand, 엉덩이 Leg,
            무릎 Shin, 발목 Foot, 발끝 ToeEnd. 뒤꿈치·코·귀는 근사점).
  k2의 근사점(뒤꿈치를 4cm 아래로 등)은 y가 위인 좌표를 가정하므로, 카메라 좌표(y 아래)는 y를 뒤집어 넣고 다시 뒤집는다.
  좌표 방향, 화면 투영, MediaPipe npz와 맞추는 방법은 s18의 함수(to_npz_frame, project, to_rows)를 그대로 쓴다.

입력: data/gemx_out/aist/<시퀀스 c01>.npz (colab/gemx_batch.py 결과)
출력: data/aist_keypoints_gemx/fps30/<시퀀스 cAll>.npz
      data, image, fps, total_frames, world_global, frames, src_frames, src_fps, method="gemx"
사용: python s28_gemx_to_mediapipe.py
      python s28_gemx_to_mediapipe.py --kicks   # 발차기 영상 (실험 E): data/gemx_out/{train,test,test2}/<클래스>/
                                                 → data/{raw,test,test2}_keypoints_gemx/<클래스>/
  --kicks 는 s18과 같이 같은 영상의 MediaPipe npz에 있는 프레임만 남긴다 (s2가 자르는 윈도우가 data/dataset과 1:1로 같아지게).
"""
import argparse
from pathlib import Path

import numpy as np

from common import DATA_DIR
from k2_kimodo_to_mediapipe import SOMA77, soma_to_mp33
from s18_hmr_to_mediapipe import FLIP, project, to_npz_frame, to_rows


def soma_names_to_mp33(J, names, y_down):
    """J: (T,77,3) SOMA 관절, names: 관절 이름 → (T,33,3) 같은 좌표계. y_down=True면 카메라 좌표(y 아래)"""
    names = [str(n) for n in names]
    if names != SOMA77:
        idx = {n: i for i, n in enumerate(names)}
        missing = [n for n in SOMA77 if n not in idx]
        if missing:
            raise SystemExit(f"SOMA 관절 이름이 없음: {missing[:5]}")
        J = J[:, [idx[n] for n in SOMA77]]
    J = np.asarray(J, np.float32)
    if y_down:
        return soma_to_mp33(J * FLIP) * FLIP
    return soma_to_mp33(J)


SPLIT_DIR = {"train": "raw_keypoints", "test": "test_keypoints", "test2": "test2_keypoints"}


def convert(path, ref_path, match=False):
    z = np.load(path)
    names = z["joint_names"]
    mp_cam = soma_names_to_mp33(z["joints_incam"], names, y_down=True)
    world = to_npz_frame(mp_cam)
    step, src_frames, src_fps = int(z["step"]), z["src_frames"], float(z["src_fps"])
    frames = src_frames // step
    total = int(np.ceil(int(z["n_src_frames"]) / step))
    fps = src_fps / step
    info = dict(frames=len(frames), fps=fps)
    if ref_path.exists():                                    # MediaPipe npz와 축 방향·거리 확인 (s18과 같은 방법)
        r = np.load(ref_path, allow_pickle=True)
        fps = float(r["fps"]) if "fps" in r.files else fps
        info["ref_total"] = int(r["total_frames"]) if "total_frames" in r.files else None
        d = np.asarray(r["data"], np.float64)
        ref = {}
        for f in np.unique(d[:, 0]):
            rows = d[d[:, 0] == f]
            if len(rows) == 33:
                ref[int(f)] = rows[np.argsort(rows[:, 1]), 2:5]
        common = [i for i, f in enumerate(frames) if int(f) in ref]
        if match:                                            # --kicks: MediaPipe npz에 있는 프레임만 (s18의 match와 같음)
            use = np.isin(frames, list(ref))
            info["dropped"] = int((~use).sum())
            info["ref_only"] = int(len(set(ref) - set(frames.tolist())))
        if len(common) > 10:
            a = world[common][:, 11:29]
            b = np.stack([ref[int(frames[i])] for i in common])[:, 11:29]
            info["axis_corr"] = [float(np.corrcoef(a[..., c].ravel(), b[..., c].ravel())[0, 1]) for c in range(3)]
            info["diff_mm"] = float(np.linalg.norm(a - b, axis=2).mean() * 1000)
        img_ref = np.asarray(r["image"], np.float64)
        img = project(mp_cam, z["K"])
        ok = frames < len(img_ref)
        a2, b2 = img[ok][:, 11:29, :2], img_ref[frames[ok]][:, 11:29, :2]
        good = np.isfinite(b2).all((1, 2)) & (np.abs(b2).sum((1, 2)) > 0)
        if good.any():
            info["reproj_px"] = float(np.median(np.linalg.norm(a2[good] - b2[good], axis=2)))
    keep = use if match and ref_path.exists() else np.ones(len(frames), bool)
    save = dict(data=to_rows(frames[keep], world[keep]), image=np.full((total, 33, 4), np.nan, np.float32), fps=fps, total_frames=total,
                world_global=soma_names_to_mp33(z["joints_global"], names, y_down=False), frames=frames, src_frames=src_frames,
                src_fps=src_fps, method="gemx")
    ok = frames < total
    save["image"][frames[ok]] = project(mp_cam, z["K"])[ok]
    return save, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--src", default="gemx_out/aist", help="data/ 아래 GEM-X 결과 폴더")
    ap.add_argument("--kicks", action="store_true", help="E: data/gemx_out/{train,test,test2} → data/*_keypoints_gemx (MediaPipe 프레임만)")
    ap.add_argument("--out-suffix", default="_gemx", help="--kicks 저장 폴더 접미사 (기본 _gemx)")
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.kicks:
        return convert_kicks(data, a.out_suffix)
    paths = sorted((data / a.src).glob("*.npz"))
    if not paths:
        raise SystemExit(f"GEM-X 결과가 없음: {data / a.src}")
    for p in paths:
        seq = p.stem.replace("_c01_", "_cAll_")
        dst = data / "aist_keypoints_gemx" / "fps30" / f"{seq}.npz"
        save, info = convert(p, data / "aist_keypoints" / "fps30" / f"{seq}.npz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **save)
        msg = f"[ok] {seq}: {info['frames']} frames, {info['fps']:.2f}fps"
        if info.get("ref_total") is not None and info["ref_total"] != save["total_frames"]:
            msg += f"  ⚠ MediaPipe npz의 프레임 수({info['ref_total']})와 다름({save['total_frames']})"
        if "axis_corr" in info:
            c = info["axis_corr"]
            msg += f", MediaPipe와 상관 x {c[0]:.2f} y {c[1]:.2f} z {c[2]:.2f}, 평균 거리 {info['diff_mm']:.0f}mm"
            if min(c) < 0:
                msg += "  ⚠ 축 방향 확인 필요"
        if "reproj_px" in info:
            msg += f", 화면에서 MediaPipe와 거리 중앙값 {info['reproj_px']:.0f}px"
        print(msg)


def convert_kicks(data, suffix):
    src = data / "gemx_out"
    paths = sorted(p for sp in SPLIT_DIR for p in (src / sp).rglob("*.npz"))
    if not paths:
        raise SystemExit(f"GEM-X 결과가 없음: {src}/{{train,test,test2}}")
    for p in paths:
        rel = p.relative_to(src)
        dst = data / f"{SPLIT_DIR[rel.parts[0]]}{suffix}" / Path(*rel.parts[1:])
        ref = data / SPLIT_DIR[rel.parts[0]] / Path(*rel.parts[1:])
        save, info = convert(p, ref, match=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **save)
        msg = f"[ok] {rel}: {info['frames']} frames, {info['fps']:.2f}fps"
        if not ref.exists():
            msg += "  ⚠ 같은 이름의 MediaPipe npz가 없음"
        if info.get("ref_total") is not None and info["ref_total"] != save["total_frames"]:
            msg += f"  ⚠ MediaPipe npz의 프레임 수({info['ref_total']})와 다름({save['total_frames']})"
        if "axis_corr" in info:
            c = info["axis_corr"]
            msg += f", MediaPipe와 상관 x {c[0]:.2f} y {c[1]:.2f} z {c[2]:.2f}, 평균 거리 {info['diff_mm']:.0f}mm"
            if min(c) < 0:
                msg += "  ⚠ 축 방향 확인 필요"
        if "reproj_px" in info:
            msg += f", 화면 거리 중앙값 {info['reproj_px']:.0f}px"
        if info.get("dropped") or info.get("ref_only"):
            msg += f", MediaPipe에 없는 프레임 {info.get('dropped', 0)}개 뺌" + (f"  ⚠ GEM-X에 없는 프레임 {info['ref_only']}개" if info.get("ref_only") else "")
        print(msg)


if __name__ == "__main__":
    main()
