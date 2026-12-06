"""mocap/ (영상 하나 → BVH) 시험. GPU·GEM-X 없이 돈다.

  1. 후처리가 보고서에서 고른 설정(s72의 C1F1)과 같은 BVH를 쓰는지 (AIST++ 예시 하나, 바이트 단위. 공중 프레임이 없는 시퀀스라 높이 규칙 c와 ce가 같다)
  2. --contact c2: GEM-X 접촉 값이 있으면 그것으로 판정하고, 없으면 멈추는지
  3. 프레임 고르기가 gemx_batch.rewrite_video와 같은지
  4. run.py 배관: 가짜 영상으로 MediaPipe 단계 → 미리 둔 GEM-X 결과로 후처리 단계 (사람이 없는 영상이라 MediaPipe 검출은 0)
  5. 높이 규칙 ce: 공중 판정·닿은 프레임 높이는 c와 같고 공중 경계의 골반 단차가 작은지 (회오리 GEM-X 결과 하나)
  6. run.py --camera: 기본은 static이고 work/gemx를 쓰며, background면 work/gemx_background를 쓰고 report.json에 모드와 회전 크기를 적는지
  7. gemx_batch --camera-mode: 주지 않으면 static이고, GEM-X 결과에 카메라 회전이 있어도 저장 항목은 camera_mode 하나만 늘어나는지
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
        assert (out / "clip.bvh").exists() and (out / "clip_mixamo.bvh").exists()
        log = json.load(open(out / "clip_run.json", encoding="utf-8"))
        assert set(log["stages"]) == {"mediapipe", "post", "preview"} and log["stages"]["mediapipe"]["detected"] == 0
        rep = json.load(open(out / "clip_report.json", encoding="utf-8"))
        assert rep["camera_mode"] == "static" and "camera_rotation_max_deg" not in rep, "camera_mode가 없는 예전 결과는 static"
        assert rep["preview_frames"] == 20, "확인 영상은 GEM-X가 쓴 프레임(두 프레임마다 하나)만 담는다"
        cap = cv2.VideoCapture(str(out / "clip_preview.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert n == 20


def test_run_camera_option():
    """--camera background: GEM-X 결과를 work/gemx_background에서 읽고 report.json에 모드와 카메라 회전 크기를 적는다"""
    import cv2
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        video = d / "clip.mp4"
        wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
        for _ in range(5):
            wr.write(np.zeros((48, 64, 3), np.uint8))
        wr.release()
        z = load_npz(GEMX)
        th = np.radians(np.linspace(0, 20, len(z["src_frames"])))                 # 0도에서 20도까지 도는 카메라
        Rc = np.zeros((len(th), 3, 3), np.float32)
        Rc[:, 0, 0], Rc[:, 0, 2], Rc[:, 1, 1], Rc[:, 2, 0], Rc[:, 2, 2] = np.cos(th), np.sin(th), 1, -np.sin(th), np.cos(th)
        out = d / "out"
        (out / "work" / "gemx_background").mkdir(parents=True)
        np.savez(out / "work" / "gemx_background" / "clip.npz", **z, camera_mode=np.asarray("background"), camera_R_w2c=Rc)
        cmd = [sys.executable, str(REPO / "mocap" / "run.py"), str(video), "--out", str(out), "--no-select", "--no-preview",
               "--stages", "post", "--camera", "background"]
        subprocess.run(cmd, check=True, capture_output=True)
        rep = json.load(open(out / "clip_report.json", encoding="utf-8"))
        assert rep["camera_mode"] == "background" and abs(rep["camera_rotation_max_deg"] - 20) < 0.01
        assert not (out / "work" / "gemx").exists(), "static 결과 폴더를 건드리면 안 됨"
        r = subprocess.run(cmd[:-2], capture_output=True)                          # 기본(static)은 work/gemx를 찾는다
        assert r.returncode != 0 and "gemx" in r.stderr.decode("utf-8", "replace")


def test_mixamo_skeleton():
    """Mixamo 뼈대: 이름과 부모 구조, T자세 쉬는 자세, 다시 읽은 관절 위치 (목 두 마디를 합친 머리만 조금 다름)"""
    from s25_export_bvh import read_bvh
    with tempfile.TemporaryDirectory() as d:
        rep = pp.process(GEMX, d, MP)
        k = rep["skeletons"]["mixamo"]
        names, parents, offsets, data, _ = read_bvh(Path(d) / k["bvh"])
        par = {n: (names[p] if p >= 0 else None) for n, p in zip(names, parents)}
        assert par["Hips"] is None and par["Spine"] == "Hips" and par["Neck"] == "Spine2" and par["Head"] == "Neck"
        assert par["LeftUpLeg"] == "Hips" and par["LeftLeg"] == "LeftUpLeg" and par["LeftFoot"] == "LeftLeg"
        assert par["LeftArm"] == "LeftShoulder" and par["RightHand"] == "RightForeArm"
        off = dict(zip(names, offsets))
        assert off["LeftForeArm"][0] > 20 and off["RightForeArm"][0] < -20, "팔이 옆으로 뻗은 T자세가 아님"
        assert off["LeftLeg"][1] < -30 and off["LeftToeBase"][2] > 5, "다리가 아래, 발끝이 +Z가 아님"
        from s35_export_bvh_gemx import fk_from_bvh
        import retarget
        J = load_npz(Path(d) / f"{SEQ}_joints.npz")
        soma = list(J["joint_names"])
        inv = {v: k2 for k2, v in retarget.MIXAMO.items()}
        body = [n for n in names if n not in ("Head", "HeadTop_End")]
        e = np.linalg.norm(fk_from_bvh(Path(d) / k["bvh"], body) - J["joints_soma"][:, [soma.index(inv[n]) for n in body]], axis=2) * 1000
        assert e.max() < 0.01, f"머리 말고 다른 관절이 {e.max():.3f}mm 다름"
        assert k["roundtrip_err_max_mm"] < 50 and k["worst_joint"] in ("Head", "HeadTop_End")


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


def load_gemx_batch():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gemx_batch", REPO / "colab" / "gemx_batch.py")
    gb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gb)
    return gb


def test_height_rule_ce():
    """높이 규칙 ce: 공중 판정과 닿은 프레임 높이는 c와 같고, 공중으로 들어가고 나오는 프레임의 골반 단차가 작다 (회오리 영상 하나)"""
    z = load_npz(REPO / "data" / "gemx_out" / "train" / "tornado_kick" / "dJcLrZRc1Bc_115-150.0.npz")

    class Z(dict):
        files = property(lambda s: list(s.keys()))

    z = Z(z)
    assert pp.HEIGHT_RULE == "ce"
    out = {r: pp.solve(z, None, "c1", r) for r in ("c", "ce")}
    air = out["c"]["air"]
    assert air.any() and (air == out["ce"]["air"]).all(), "공중 판정이 c와 다름"
    assert np.abs(out["ce"]["base"][~air] - out["c"]["base"][~air]).max() < 1e-9, "닿은 프레임 높이가 c와 다름"
    tr = np.where(np.diff(air.astype(int)) != 0)[0] + 1
    step = {r: np.abs(np.diff((o["base"] - o["raw"])[:, list(pp.HIPS), 1].mean(1)))[tr - 1].max() for r, o in out.items()}
    assert step["c"] > 0.2 and step["ce"] < 0.1, f"공중 경계 단차 c {step['c']:.3f}m, ce {step['ce']:.3f}m"


def test_rotation_helpers():
    gb = load_gemx_batch()
    rng = np.random.default_rng(1)
    ax = rng.normal(size=(500, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    th = np.concatenate([rng.uniform(0, np.pi, 494), [0, 1e-8, 1e-4, np.pi - 1e-4, np.pi - 1e-8, np.pi]])
    R = gb.aa_to_mat(ax * th[:, None])
    assert np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(3), atol=1e-9)
    assert np.allclose(gb.aa_to_mat(gb.mat_to_aa(R)), R, atol=1e-6), "축각 왕복이 다름"


def test_gemx_chunk_align():
    """조각마다 세계 좌표가 다르게 돌고 밀린 가짜 GEM-X → --align-chunks 로 한 좌표계로 이어지는지"""
    gb = load_gemx_batch()
    n, L = 1000, 600
    rng = np.random.default_rng(2)
    f_all = np.arange(n)
    true = np.stack([np.stack([0.002 * f_all, 0.9 + 0.05 * np.sin(f_all / 20), 0.001 * f_all], 1)] * 4, 1)   # (n,4,3) 걷는 골반 근처 4점
    true = true + np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.5, 0], [0, 0, 0.1]])
    yaw = {}

    def Ry(t):
        return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])

    def fake_run(clip, config, device="cuda", start=0.0, duration=None):
        s0 = int(round(start * 30))
        yaw[s0] = th = rng.uniform(-np.pi, np.pi)                                   # 조각마다 다른 세계 좌표
        off = rng.normal(0, 1, 3) * [1, 0, 1]
        J = true[s0:s0 + L] @ Ry(th).T + off
        go = np.zeros((1, L, 3), np.float32)                                          # 몸 방향: 참값 0도 → 조각 좌표에서 th
        go[0, :, 1] = th
        p = dict(fake_joints=J[None].astype(np.float32), global_orient=go)
        return dict(pred_soma_params_incam=p, pred_soma_params_global=p, conditions=dict(K_fullimg=np.eye(3)[None]))

    def geometry(p):
        return dict(joints=p["fake_joints"])

    r, _, pg, _, J_glob, info = gb.run_chunks(None, {}, geometry, n, L, fake_run, align=True)
    step = np.linalg.norm(np.diff(J_glob[:, 0], axis=0), axis=1)
    assert step.max() < 0.01, f"조각 경계에서 {step.max() * 100:.1f}cm 튐"
    assert info["chunk_align_resid_mm"].max() < 0.01
    s0 = sorted(yaw)
    go = pg["global_orient"][0]
    first = gb.aa_to_mat(go[:1])[0]
    for i, f in enumerate(info["chunk_starts"]):                                     # 모든 프레임의 몸 방향이 첫 조각 좌표에서 같아야 함
        assert np.allclose(gb.aa_to_mat(go[info["chunk_of_frame"] == i]), first, atol=1e-5)
    _, _, _, _, J0, info0 = gb.run_chunks(None, {}, geometry, n, L, fake_run)     # 맞추지 않으면 튄다 (기존 동작 그대로)
    assert np.linalg.norm(np.diff(J0[:, 0], axis=0), axis=1).max() > 0.05 and "chunk_align_yaw_deg" not in info0


def test_gemx_chunk_shared_shape():
    """조각마다 몸 크기가 다른 가짜 GEM-X → --shared-shape 를 켜면 모든 프레임의 뼈 길이가 같아지는지 (S1, S2, 맞추기와 함께)"""
    import torch
    gb = load_gemx_batch()
    n, L = 1000, 600                                                         # 조각 3개, 시작 0 / 200 / 400
    size = {0: 1.00, 200: 1.04, 400: 0.95}                                   # 조각마다 다른 몸 크기

    def fake_run(clip, config, device="cuda", start=0.0, duration=None):
        s0 = int(round(start * 30))
        f = torch.arange(s0, s0 + L, dtype=torch.float32)
        sc = torch.full((1, L, 57), size[s0])
        idc = torch.full((1, L, 128), 2 * size[s0])
        root = torch.stack([0.002 * f, torch.zeros(L), torch.zeros(L)], 1)[None]
        p = dict(transl=root, scale_params=sc, identity_coeffs=idc, global_orient=torch.zeros(1, L, 3))
        return dict(pred_soma_params_incam=dict(p), pred_soma_params_global=dict(p), conditions=dict(K_fullimg=np.eye(3)[None]))

    def geometry(p):                                                         # 골반 + 위로 뼈 2개, 뼈 길이 = 0.5 * scale * identity / 2
        bone = (p["scale_params"][..., :1] * p["identity_coeffs"][..., :1] / 2) * 0.5
        up = torch.tensor([0.0, 1.0, 0.0])
        root = p["transl"]
        return dict(joints=torch.stack([root, root + bone * up, root + 2 * bone * up], 2))

    def bones(J):
        return np.linalg.norm(J[:, 1] - J[:, 0], axis=1)

    _, _, _, J0, _, info0 = gb.run_chunks(None, {}, geometry, n, L, fake_run)    # 끄면 전과 같음: 조각마다 뼈 길이가 다르다
    assert np.ptp(bones(J0)) > 0.03 and "shared_shape" not in info0
    w = np.bincount(info0["chunk_of_frame"], minlength=3)
    for method, align in (("S1", False), ("S2", False), ("S1", True)):
        _, pc, pg, J_cam, J_glob, info = gb.run_chunks(None, {}, geometry, n, L, fake_run, align=align, shared_shape=method)
        expect = (w * np.array([1.00, 1.04, 0.95])).sum() / w.sum() if method == "S1" else 1.00
        for J in (J_cam, J_glob):
            b = bones(J)
            assert np.ptp(b) < 1e-6, f"{method}: 뼈 길이가 프레임마다 {np.ptp(b) * 1000:.3f}mm 다름"
            assert np.isclose(b[0], 0.5 * expect ** 2, atol=1e-6), f"{method}: 뼈 길이 {b[0]:.4f}, 기대 {0.5 * expect ** 2:.4f}"
        for p in (pc, pg):
            assert np.allclose(np.asarray(p["scale_params"]), expect, atol=1e-6) and np.allclose(np.asarray(p["identity_coeffs"]), 2 * expect, atol=1e-6)
        assert str(info["shared_shape"]) == method and info["chunk_scale_params"].shape == (3, 57)
        assert np.allclose(info["chunk_scale_params"][:, 0], [1.00, 1.04, 0.95])
        assert np.allclose(J_cam[:, 0, 0], 0.002 * np.arange(n), atol=1e-5), "골반 위치가 바뀜"
        if align:
            assert np.linalg.norm(np.diff(J_glob[:, 0], axis=0), axis=1).max() < 0.01


def test_gemx_camera_default():
    """gemx_batch --camera-mode를 주지 않으면 static이고, 저장 항목은 camera_mode 하나만 늘어난다 (가짜 GEM-X 결과)"""
    import argparse
    import torch
    gb = load_gemx_batch()
    ap = argparse.ArgumentParser()
    gb.add_camera_arg(ap)
    mode = ap.parse_args([]).camera_mode
    assert mode == "static"
    cfg = gb.set_camera_mode({"camera": {"mode": "background"}, "other": 1}, mode)    # GEM-X 설정 파일 기본은 background
    assert cfg == {"camera": {"mode": "static"}, "other": 1}
    T = 6
    R = torch.eye(3).repeat(T, 1, 1)
    R[:, 0, 0] = 0.5
    r = {"camera": {"R_w2c": R, "diagnostics": {"skipped_samples": [2], "maximum_interpolation_gap_frames": 3}}}
    out = gb.camera_fields(mode, r, T, "x")
    assert list(out) == ["camera_mode"] and str(out["camera_mode"]) == "static"
    assert list(gb.camera_fields("background", {}, T, "x")) == ["camera_mode"]            # 조각으로 돌린 영상
    bg = gb.camera_fields("background", r, T, "x")
    assert bg["camera_R_w2c"].shape == (T, 3, 3) and bg["camera_skipped_frames"] == 1 and bg["camera_max_gap"] == 3


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok", k)
