"""
[Z2] data/dataset 과 윈도우가 1:1로 맞는 화면 2D 좌표 데이터셋 data/dataset_img 를 만든다 (docs/plans/plan_accuracy_z.md).
영상마다 world 윈도우를 다시 만들어 data/dataset 의 X와 같은지 먼저 확인하고, 같은 프레임으로 2D 윈도우를 만든다.

사용: python z0_build_img.py
"""
import json
import shutil

import numpy as np

from common import DATA_DIR, image_windows, video_to_windows

SRC = {"train": "raw_keypoints", "val": "raw_keypoints", "test": "test_keypoints"}


def main():
    ds, out = DATA_DIR / "dataset", DATA_DIR / "dataset_img"
    out.mkdir(exist_ok=True)
    videos = json.load(open(ds / "videos.json", encoding="utf-8"))
    for split in ("train", "val", "test"):
        X, g = np.load(ds / f"X_{split}.npy"), np.load(ds / f"g_{split}.npy")
        Xi = np.zeros_like(X)
        for v in videos:
            if v["split"] != split or v["windows"] == 0:
                continue
            p = DATA_DIR / SRC[split] / v["action"] / f"{v['name']}.npz"
            w, _ = video_to_windows(p)
            m = g == v["id"]
            assert np.allclose(w, X[m], atol=1e-5), f"world 윈도우가 데이터셋과 다름: {p}"
            Xi[m] = image_windows(p)
        np.save(out / f"X_{split}.npy", Xi)
        for k in ("y", "g", "m"):
            shutil.copy(ds / f"{k}_{split}.npy", out / f"{k}_{split}.npy")
        print(f"{split}: {len(Xi)} 윈도우, visibility<0.5 비율 {(Xi.reshape(len(Xi), 30, 33, 3)[..., 2] < 0.5).mean():.3f}")
    for f in ("labels.json", "videos.json"):
        shutil.copy(ds / f, out / f)
    print("->", out)


if __name__ == "__main__":
    main()
