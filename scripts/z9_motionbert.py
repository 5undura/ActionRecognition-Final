"""
[Z9] MotionBERT 사전학습 인코더(고정)로 윈도우 특징을 뽑는다 (docs/plans/plan_accuracy_z.md).
MotionBERT(Zhu et al., ICCV 2023, Apache-2.0)는 사람 2D 관절 시퀀스로 미리 학습한 Transformer다 (AMASS, Human3.6M).
가중치는 바꾸지 않고(고정) 특징만 뽑고, 그 위에 베이스라인과 같은 MLP 분류기만 학습한다 (s6_cv.py --input motionbert --model mlp).

준비 (저장소에 올리지 않음, data/ 는 .gitignore). 출처 https://huggingface.co/walterzhu/MotionBERT
  data/motionbert/lib/model/DSTformer.py
  data/motionbert/lib/model/drop.py
  data/motionbert/checkpoint/pretrain/MB_release/latest_epoch.bin
  (docs/plans/gpu_run_z.md 에 받는 명령이 있다. 인터넷에서 받은 코드를 실행하는 것이므로 실행 전에 두 .py 파일을 읽어 볼 것)

입력 변환
  1. 화면 2D 좌표(dataset_img, 합성은 world x·y) 33관절 → Human3.6M 17관절 (골반·척추·가슴은 중점으로 만듦)
  2. 윈도우마다 관절 범위로 가운데를 맞추고 [-1, 1]로 크기를 맞춤 (MotionBERT 야외 영상 추론과 같은 방식), y는 아래쪽 +
  3. 세 번째 값은 신뢰도 (visibility, 합성은 1)
특징: 인코더 출력 (N, 30, 17, 512)을 관절 평균 → 시간 평균과 시간 최댓값을 이어 붙임 → (N, 1, 1024)
"""
import sys

import numpy as np
import torch

from common import DATA_DIR

MB = DATA_DIR / "motionbert"
# H36M 17관절: 0 골반, 1~3 오른 엉덩이·무릎·발목, 4~6 왼쪽, 7 척추, 8 가슴, 9 코, 10 머리, 11~13 왼 어깨·팔꿈치·손목, 14~16 오른쪽
_ONE = {1: 24, 2: 26, 3: 28, 4: 23, 5: 25, 6: 27, 9: 0, 11: 11, 12: 13, 13: 15, 14: 12, 15: 14, 16: 16}


def to_h36m(I):
    """(N, T, 99) [x, y 위쪽 +, vis] → (N, T, 17, 3) [x, y 아래쪽 +, conf], 윈도우마다 [-1, 1]로 정규화"""
    W = I.reshape(len(I), I.shape[1], 33, 3).astype(np.float32)
    H = np.zeros((len(I), I.shape[1], 17, 3), np.float32)
    for h, m in _ONE.items():
        H[:, :, h] = W[:, :, m]
    H[:, :, 0] = W[:, :, [23, 24]].mean(2)
    H[:, :, 8] = W[:, :, [11, 12]].mean(2)
    H[:, :, 7] = (H[:, :, 0] + H[:, :, 8]) / 2
    H[:, :, 10] = W[:, :, [7, 8]].mean(2)
    H[..., 1] *= -1                                                   # y 아래쪽 + (화면 좌표 방향)
    xy = H[..., :2]
    lo, hi = xy.min(axis=(1, 2), keepdims=True), xy.max(axis=(1, 2), keepdims=True)
    c, s = (lo + hi) / 2, (hi - lo).max(-1, keepdims=True) / 2
    H[..., :2] = (xy - c) / np.maximum(s, 1e-6)
    return H


def load_encoder(device):
    sys.path.insert(0, str(MB))
    from lib.model.DSTformer import DSTformer
    m = DSTformer(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512, depth=5, num_heads=8, mlp_ratio=2,
                  maxlen=243, num_joints=17, att_fuse=True)
    # weights_only=True: 가중치 파일 안에 든 코드는 실행하지 않고 숫자만 읽는다
    ck = torch.load(MB / "checkpoint/pretrain/MB_release/latest_epoch.bin", map_location="cpu", weights_only=True)
    m.load_state_dict({k.replace("module.", "", 1): v for k, v in ck["model_pos"].items()}, strict=True)
    return m.eval().to(device)


@torch.no_grad()
def encode(I, device="cpu", batch=64):
    m = load_encoder(device)
    H = torch.from_numpy(to_h36m(I))
    out = []
    for i in range(0, len(H), batch):
        r = m.get_representation(H[i:i + batch].to(device)).mean(2)    # (B, T, 512) 관절 평균
        out.append(torch.cat([r.mean(1), r.max(1).values], -1).cpu())
    return torch.cat(out).numpy()[:, None, :].astype(np.float32)        # (N, 1, 1024)


def cached_features(I, tag, device="cpu"):
    """특징은 한 번만 뽑아 data/motionbert/features_<tag>_<N>.npy 에 저장해 두고 다시 쓴다 (인코더가 고정이라 매번 같음)"""
    p = MB / f"features_{tag}_{len(I)}.npy"
    if p.exists():
        return np.load(p)
    F = encode(I, device)
    np.save(p, F)
    return F
