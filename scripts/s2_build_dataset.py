"""
[2단계] 관절 좌표(npz) → 학습용 데이터셋 (30프레임 윈도우)

제공 코드 p2_create_dataset.py 와 같은 점
  - SEQ_LENGTH=30, STRIDE=15, VAL_RATIO=0.2, SEED=42
  - 영상 단위로 train/val 분리 (같은 영상의 윈도우가 train과 val에 섞이지 않게, 데이터 누수 방지)
달라진 점
  - test셋 추가: data/test_keypoints/<동작>/ 의 영상은 test로만 쓴다 (학습·모델 선택에 절대 사용 안 함)
  - 사람이 안 잡힌 프레임: 짧으면 보간, 길면 구간 분리 (common.fill_gaps)
    → 제공 코드는 NaN이 있으면 에러, 빠진 프레임은 그냥 이어 붙였음
  - 윈도우마다 '어느 영상에서 왔는지'(video id)를 같이 저장
    → 테스트에서 영상 단위 정확도 계산, 영상 수 학습 곡선(E9) 실험에 사용
  - 데이터셋 요약을 results/dataset_summary.json 에 저장 (보고서의 데이터셋 표)

출력 (data/dataset/):
  X_{train,val,test}.npy  (N, 30, 99)   y_*.npy (N,)   g_*.npy (N,) = video id
  m_*.npy (N,) = 윈도우의 움직임 점수 (common.window_motion, s3의 --min-motion 필터용)
  labels.json   videos.json (video id → 이름/동작/split)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DATA_DIR, RESULTS_DIR, SEQ_LENGTH, STRIDE, list_class_dirs, video_to_windows, window_motion

VAL_RATIO = 0.2
SEED = 42


def split_videos(paths, rng):
    """제공 코드 split_video_paths 와 같은 방식 (영상 목록을 섞은 뒤 20%를 val로)"""
    paths = list(paths)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("동작마다 영상이 최소 2개 있어야 train/val로 나눌 수 있음")
    n_val = min(max(1, round(len(paths) * VAL_RATIO)), len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--keep-excluded", action="store_true",
                    help="sources.csv의 use=no 영상도 포함 (데이터 정리 전·후 비교용) → data/dataset<sfx>_all")
    ap.add_argument("--drop", default="",
                    help="쉼표로 구분한 video_id를 빼고 data/dataset<sfx>_<--name>에 저장 (영상 추가 전·후 대조용)")
    ap.add_argument("--name", default="")
    ap.add_argument("--seq", type=int, default=SEQ_LENGTH, help="L: 윈도우 길이 (기본 30). 30이 아니면 data/dataset<sfx>_seq<N>에 저장")
    ap.add_argument("--source", choices=["raw", "provided", "ours", "swapfix", "hmr", "gemx", "gemx_sel"], default="raw",
                    help="실험 3: 어떤 키포인트로 만들지. raw=원본, provided=제공 후처리, ours=내 후처리 (s1b 먼저), hmr=GVHMR 좌표 (s18 먼저), gemx=GEM-X 좌표 (s28 --kicks 먼저), "
                         "gemx_sel=사람 고르기를 붙인 GEM-X 좌표 (s61 먼저, docs/mocap/mocap_gemx_select.md)")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = ap.parse_args()
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)
    sfx = "" if args.source == "raw" else f"_{args.source}"
    out_dir = data_dir / (f"dataset{sfx}" + ("_all" if args.keep_excluded else "") + (f"_{args.name}" if args.name else "")
                          + (f"_seq{args.seq}" if args.seq != SEQ_LENGTH else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    class_dirs = list_class_dirs(data_dir / f"raw_keypoints{sfx}")
    if not class_dirs:
        raise SystemExit(f"동작 폴더 없음: {data_dir / 'raw_keypoints'}  (먼저 s1 실행)")
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    rng = np.random.default_rng(SEED)

    buckets = {s: {"X": [], "y": [], "g": [], "m": []} for s in ("train", "val", "test")}
    videos, summary = [], {"labels": labels, "seq_length": SEQ_LENGTH, "stride": STRIDE,
                           "val_ratio": VAL_RATIO, "seed": SEED, "classes": {}}

    def add(path, split, label, action):
        X, st = video_to_windows(path, args.seq)
        vid = len(videos)
        videos.append(dict(id=vid, name=path.stem, action=action, split=split, **st))
        if len(X) == 0:
            print(f"  ⚠ 건너뜀 (사용 가능한 30프레임 구간 없음): {split}/{action}/{path.name}")
            return
        buckets[split]["X"].append(X)
        buckets[split]["y"].append(np.full(len(X), label, np.int64))
        buckets[split]["g"].append(np.full(len(X), vid, np.int64))
        buckets[split]["m"].append(window_motion(X))

    # sources.csv에서 use=no 로 표시한 영상은 뺀다 (예: 화면에 두 사람이라 엉뚱한 사람을 추적한 영상)
    excluded = set()
    src = Path(__file__).resolve().parent.parent / "sources.csv"
    if src.exists():
        import csv
        excluded = {r["video_id"] for r in csv.DictReader(open(src, encoding="utf-8")) if r.get("use", "yes") == "no"}
    if args.keep_excluded:
        excluded = set()
    excluded |= {v for v in args.drop.split(",") if v}

    def keep(p):
        return p.stem.rsplit("_", 1)[0] not in excluded

    for d in class_dirs:
        label = labels[d.name]
        train_paths, val_paths = split_videos(sorted(p for p in d.glob("*.npz") if keep(p)), rng)
        test_dir = data_dir / f"test_keypoints{sfx}" / d.name
        test_paths = sorted(p for p in test_dir.glob("*.npz") if keep(p)) if test_dir.exists() else []
        for split, paths in (("train", train_paths), ("val", val_paths), ("test", test_paths)):
            for p in paths:
                add(p, split, label, d.name)
        summary["classes"][d.name] = {
            s: {"videos": sum(1 for v in videos if v["action"] == d.name and v["split"] == s),
                "windows": int(sum(v["windows"] for v in videos if v["action"] == d.name and v["split"] == s))}
            for s in ("train", "val", "test")}
        c = summary["classes"][d.name]
        print(f"{d.name:15s} train {c['train']['videos']:2d}영상/{c['train']['windows']:4d}윈도우 | "
              f"val {c['val']['videos']:2d}/{c['val']['windows']:4d} | test {c['test']['videos']:2d}/{c['test']['windows']:4d}")
        if not test_paths:
            print(f"  경고: {d.name}: test 영상 없음 (data/test_videos/{d.name}/)")

    for s, b in buckets.items():
        X = np.concatenate(b["X"]) if b["X"] else np.zeros((0, SEQ_LENGTH, 99), np.float32)
        y = np.concatenate(b["y"]) if b["y"] else np.zeros(0, np.int64)
        g = np.concatenate(b["g"]) if b["g"] else np.zeros(0, np.int64)
        np.save(out_dir / f"X_{s}.npy", X.astype(np.float32))
        np.save(out_dir / f"y_{s}.npy", y)
        np.save(out_dir / f"g_{s}.npy", g)
        np.save(out_dir / f"m_{s}.npy", np.concatenate(b["m"]) if b["m"] else np.zeros(0, np.float32))
        summary[f"n_{s}"] = int(len(X))

    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(out_dir / "videos.json", "w", encoding="utf-8") as f:
        json.dump(videos, f, indent=2, ensure_ascii=False)
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / f"dataset_summary{sfx}{'_' + args.name if args.name else ''}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n저장: {out_dir}  (train {summary['n_train']}, val {summary['n_val']}, test {summary['n_test']} 윈도우)")


if __name__ == "__main__":
    main()
