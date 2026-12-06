"""mocap/ (영상 하나 → BVH) 시험. GPU·GEM-X 없이 돈다.

  1. 후처리가 보고서에서 고른 설정(s72의 C1F1)과 같은 BVH를 쓰는지 (AIST++ 예시 하나, 바이트 단위)
  2. --contact c2: GEM-X 접촉 값이 있으면 그것으로 판정하고, 없으면 멈추는지
  3. 프레임 고르기가 gemx_batch.rewrite_video와 같은지
  4. run.py 배관: 가짜 영상으로 MediaPipe 단계 → 미리 둔 GEM-X 결과로 후처리 단계 (사람이 없는 영상이라 MediaPipe 검출은 0)
사용: python tests/test_mocap.py   (pytest가 있으면 python -m pytest tests 로도 된다)
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "mocap"))
import postprocess as pp  # noqa: E402
import run  # noqa: E402

SEQ = "gBR_sBM_c01_d04_mBR0_ch01"
GEMX = REPO / "data" / "gemx_out" / "aist" / f"{SEQ}.npz"
MP = REPO / "data" / "aist_keypoints" / "fps30" / f"{SEQ.replace('_c01_', '_cAll_')}.npz"
REF = REPO / "results" / "bvh" / "foot_slide2" / f"{SEQ}_gemx_C1F1.bvh"


def load_npz(path):
    """npz를 읽고 바로 닫는다 (Windows에서는 열린 파일이 있으면 임시 폴더를 지우지 못한다)"""
    with np.load(path, allow_pickle=True) as f:
        return {k: f[k] for k in f.files}


def test_post_matches_report_setting():
    with tempfile.TemporaryDirectory() as d:
        rep = pp.process(GEMX, d, MP)
        assert (Path(d) / f"{SEQ}.bvh").read_bytes() == REF.read_bytes(), "s72 C1F1 BVH와 다름"
        assert rep["bvh_roundtrip_err_max_mm"] < 0.01
        z = load_npz(Path(d) / f"{SEQ}_joints.npz")
        assert z["world_mp33"].shape == (rep["frames"], 33, 3) and z["contact"].shape == (rep["frames"], 2)
        low = z["world_mp33"][:, 29:33, 1].min(1)
        assert abs(np.median(low)) < 0.05, "발이 바닥(y=0) 근처가 아님"


def test_contact_c2():
    import s70_foot_contact as fc
    z = dict(np.load(GEMX, allow_pickle=True))
    with tempfile.TemporaryDirectory() as d:
        try:
            pp.process(GEMX, d, contact="c2")
            raise AssertionError("접촉 값이 없는데 c2가 돌았다")
        except ValueError:
            pass
        rng = np.random.default_rng(0)
        z["static_conf_logits"] = rng.normal(0, 3, (len(z["src_frames"]), 6)).astype(np.float32)
        z["contact_names"] = np.asarray(pp_names())
        src = Path(d) / "with_contact.npz"
        np.savez(src, **z)
        rep = pp.process(src, d, contact="c2")
        out = load_npz(Path(d) / "with_contact_joints.npz")
        prob = 1 / (1 + np.exp(-z["static_conf_logits"].astype(np.float64)))
        fps = float(z["src_fps"]) / int(z["step"])
        assert np.array_equal(out["contact"], fc.gemx_contact(prob, fps, pp.C2_THRESHOLD))
        assert rep["has_gemx_contact"] and out["contact_prob"].shape == (len(prob), 6)


def pp_names():
    return ("left_ankle", "left_foot", "right_ankle", "right_foot", "left_wrist", "right_wrist")


def test_frame_step():
    for fps, step in ((24, 1), (25, 1), (29.97, 1), (30, 1), (44.9, 1), (50, 2), (59.94, 2), (60, 2), (120, 4)):
        assert run.frame_step(fps) == step, (fps, run.frame_step(fps))


def test_run_plumbing():
    import cv2
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        video = d / "clip.mp4"
        wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60, (160, 120))
        for i in range(40):
            f = np.full((120, 160, 3), 40, np.uint8)
            cv2.circle(f, (20 + 3 * i, 60), 10, (255, 255, 255), -1)
            wr.write(f)
        wr.release()
        out = d / "out"
        (out / "work" / "gemx").mkdir(parents=True)
        shutil.copy(GEMX, out / "work" / "gemx" / "clip.npz")              # GEM-X 단계 대신 미리 둔 결과
        cmd = [sys.executable, str(REPO / "mocap" / "run.py"), str(video), "--out", str(out), "--no-select", "--stages", "mediapipe", "post"]
        subprocess.run(cmd, check=True, capture_output=True)
        m = load_npz(out / "work" / "mediapipe" / "clip.npz")
        assert list(m["src_frames"]) == list(range(0, 40, 2)), "60fps 영상은 두 프레임마다 하나"
        assert (out / "clip.bvh").exists()
        log = json.load(open(out / "clip_run.json", encoding="utf-8"))
        assert set(log["stages"]) == {"mediapipe", "post"} and log["stages"]["mediapipe"]["detected"] == 0


def test_gemx_chunk_contact_merge():
    """gemx_batch.run_chunks가 접촉 로짓도 관절과 같은 조각·프레임에서 고르는지 (가짜 GEM-X)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gemx_batch", REPO / "colab" / "gemx_batch.py")
    gb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gb)
    n, L = 1000, 600                                                         # 조각 3개 (겹침 300프레임 이상)

    def fake_run(clip, config, device="cuda", start=0.0, duration=None):
        s0 = int(round(start * 30))
        f = np.arange(s0, s0 + L, dtype=np.float32)
        p = dict(body_pose=f[None, :, None].repeat(3, 2))
        return dict(pred_soma_params_incam=p, pred_soma_params_global=p, conditions=dict(K_fullimg=np.eye(3)[None]),
                    static_conf_logits=np.stack([f + c * 0.1 for c in range(6)], 1)[None])

    def geometry(p):
        return dict(joints=p["body_pose"][:, :, None, :1].repeat(3, 3))     # (1,L,1,3), 값 = 원래 프레임 번호

    r, _, _, J_cam, _, info = gb.run_chunks(None, {}, geometry, n, L, fake_run)
    assert len(info["chunk_starts"]) == 3
    assert np.array_equal(J_cam[:, 0, 0], np.arange(n)), "관절이 원래 프레임 순서가 아님"
    cl = gb.contact_logits(r)
    assert cl.shape == (n, 6) and np.allclose(cl[:, 0], np.arange(n)) and np.allclose(cl[:, 5], np.arange(n) + 0.5)
    assert gb.contact_logits(dict()) is None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
