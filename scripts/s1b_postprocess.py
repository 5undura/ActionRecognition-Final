"""
[1b단계] 키포인트에 후처리를 적용해 '입력 데이터 비교' 실험용 폴더를 만든다 (실험 3: 원본 vs 후처리 입력)

  data/raw_keypoints/<동작>/*.npz   →  data/raw_keypoints_provided/<동작>/   (교수님 제공 후처리 p1_2)
                                     →  data/raw_keypoints_ours/<동작>/       (별도 과제에서 만든 7단계 후처리)
  test_keypoints 도 똑같이.  형식은 원본 npz와 같아서 s2가 그대로 읽는다.

ours = 보간 → 튀는 값 제거 → 떨림 제거(6Hz) → 뼈 길이 고정 → 기울기 보정 → 디딘 발 고정 → 발 접촉 기반 높이
       (실제 영상용 접촉 판정 --ground-window 3초). 2D 화면 좌표가 없는 옛 npz는 높이 복원만 빼고 적용.
사용: python s1b_postprocess.py
"""
import argparse
from pathlib import Path

import numpy as np

import motion_post as pp
from common import DATA_DIR, list_class_dirs


def to_rows(frames, seq):
    T = len(frames)
    return np.column_stack([np.repeat(frames, 33), np.tile(np.arange(33), T), seq.reshape(-1, 3), np.ones(T * 33)])


def ours(path, fps, ground_window=3.0):
    frames, world = pp.provided_load(path)
    z = np.load(path, allow_pickle=True)
    has_img = "image" in z.files and np.isfinite(z["image"][:, 0, 0]).sum() > 10
    image = z["image"] if has_img else np.full((frames.max() + 1, 33, 4), np.nan, np.float32)
    if not has_img:                                      # 2D가 없으면 보간용으로 가짜 화면 좌표를 채움 (높이 복원은 생략)
        image[frames] = 0
    t, raw, img, _ = pp.fill_gaps(frames, world, image)
    pp.CONTACT.update(window_s=ground_window, fps=fps)
    seq, img_s = pp.hampel(raw, floor=0.01)[0], pp.hampel(img, floor=2.0)[0]
    seq, img_s = pp.smooth(seq, fps), pp.smooth(img_s, fps)
    seq = pp.fix_bones(seq)
    if has_img:
        contact, gpx, lpx = pp.detect_contact(img_s)
        seq, _ = pp.level(seq, contact)
        seq, _ = pp.foot_lock(seq, pp.foot_contact_each(img_s, gpx, lpx), fps)
        out, _, _ = pp.height(seq, img_s, contact, fps, gpx)
    else:
        seq, _ = pp.level(seq, np.ones(len(seq), bool))
        out = seq.copy()
        out[:, :, 1] -= out[:, pp.FOOT, 1].min(1)[:, None]
    return t, out, has_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    a = ap.parse_args()
    data = Path(a.data_dir)
    for split in ("raw_keypoints", "test_keypoints"):
        for cdir in list_class_dirs(data / split):
            for path in sorted(cdir.glob("*.npz")):
                z = np.load(path, allow_pickle=True)
                fps = float(z["fps"]) if "fps" in z.files else 30.0
                frames, world = pp.provided_load(path)
                prov = pp.provided_height_correction(world)
                t, our, has_img = ours(path, fps)
                for name, fr, seq in (("provided", frames, prov), ("ours", t, our)):
                    dst = data / f"{split}_{name}" / cdir.name / path.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(dst, data=to_rows(fr, seq), fps=fps)
                print(f"[ok] {split}/{cdir.name}/{path.name}: provided {len(frames)}f, ours {len(t)}f"
                      + ("" if has_img else " (2D 없음 → 높이 복원 생략)"))


if __name__ == "__main__":
    main()
