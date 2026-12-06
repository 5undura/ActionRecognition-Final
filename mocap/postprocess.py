"""
GEM-X 결과 하나를 BVH와 관절 파일로 만드는 후처리 (mocap/run.py의 마지막 단계, GPU 필요 없음)

순서는 보고서 6장에서 고른 설정 그대로다 (docs/mocap_foot_slide2.md, scripts/s72_foot_slide2_posthoc.py의 C1F1).
  1. GEM-X 카메라 좌표·세계 좌표를 MediaPipe 33관절 자리로 바꾼다 (s28.soma_names_to_mp33).
  2. 골반 높이 복원 + 공중 판정 규칙 c + 공중 구간 앞뒤 잇기 = s26.height_with_rule의 ce. 몸 전체를 수직으로 옮긴다.
     (ce는 공중으로 들어가고 나오는 프레임에서 골반이 수십 cm 건너뛰던 것을 고친 것, results/capture/mocap_height_step.md)
  3. 디딤 판정. 기본 C1 = 3D 발 높이·속도 + MediaPipe 2D 발 속도 (s70_foot_contact.contact_c1, AIST++에서 고른 h 0.12, v 0.5, k 0.5).
     --contact c2 이면 GEM-X 접촉 확률 0.25 넘는 프레임 (gemx_batch.py --save-contact 로 저장한 값이 있을 때만).
  4. 디딘 발목이 수평으로 안 움직이게 몸 전체를 옮긴다 (s36.fix_trajectory, F1).
  5. SOMA 뼈대로 BVH를 쓰고, 다시 읽어 순운동학으로 관절을 구해 원래 관절과 거리를 잰다 (s35.skeleton, write_bvh, fk_from_bvh).
옮기는 것은 몸 전체(골반 위치)뿐이라 관절 각도는 GEM-X 그대로다.

출력 (<out>/<이름>):
  <이름>.bvh            SOMA 뼈대 (손가락 빼면 관절 수가 줄어든다), 단위 m가 아니라 BVH 관례대로 cm
  <이름>_joints.npz     world_mp33 (T,33,3) [m] y 위·바닥 y=0, joints_soma (T,J,3) BVH와 같은 관절,
                        contact (T,2) 왼발·오른발 디딤, air (T,) 공중, root_shift (T,3) 옮긴 양, src_frames, fps,
                        contact_prob (T,6) GEM-X 접촉 확률 (있을 때만)
  <이름>_mixamo.bvh     같은 동작을 Mixamo 이름 22관절 뼈대로 (mocap/retarget.py, T자세·+Z 앞·+Y 위 그대로). 목 두 마디를 하나로 합쳐서
                        머리 위치가 SOMA BVH와 조금 다를 수 있고, 그 차이를 보고 파일 skeletons에 적는다
  <이름>_report.json    프레임 수, 디딤·공중 비율, 옮긴 양, BVH 왕복 오차, 조각 경고 등
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

C1 = dict(h=0.12, v=0.5, k=0.5)          # results/capture/foot_slide2_tune.json 의 c1 (AIST++ 처음 30 시퀀스에서 고름)
C2_THRESHOLD = 0.25                     # docs/mocap_foot_slide2.md 사후 비교 C2
HEIGHT_RULE = "ce"                      # s26.height_with_rule. 보고서 표 13·14와 s72 C1F1은 c (ce와 공중 프레임 높이만 다름)
HIPS = (23, 24)


def load_mediapipe(z, kp_path):
    """GEM-X 프레임마다의 MediaPipe 2D. 파일이 없으면 None (C1이 3D만으로 판정한다)"""
    if kp_path is None:
        return None
    from s72_foot_slide2_posthoc import mp_for
    return mp_for(z, kp_path)


def contact_prob(z):
    if "static_conf_logits" not in z.files:
        return None
    return 1.0 / (1.0 + np.exp(-z["static_conf_logits"].astype(np.float64)))


def solve(z, mp=None, contact="c1", height_rule=None):
    """GEM-X npz (np.load 결과) → 최종 세계 좌표와 중간값 dict. 파일을 쓰지 않는다 (시험용)."""
    import s22_hybrid as hy
    import s36_foot_slide as s36
    import s70_foot_contact as fc
    from s18_hmr_to_mediapipe import project
    from s26_flight_fix import height_with_rule
    from s28_gemx_to_mediapipe import soma_names_to_mp33

    names = z["joint_names"]
    fps = float(z["src_fps"]) / int(z["step"])
    C = soma_names_to_mp33(z["joints_incam"], names, y_down=True).astype(np.float64)
    W = soma_names_to_mp33(z["joints_global"], names, y_down=False).astype(np.float64)
    R = hy.world_to_cam_rot(W, C)
    img = project(C, z["K"])[..., :2].astype(np.float64)
    h, ground, _ = height_with_rule(hy.to_npz_frame(W, R), img, fps, height_rule or HEIGHT_RULE, W)
    base = hy.set_pelvis_height(W, h)
    static = fc.static_frames(R)
    prob = contact_prob(z)
    if contact == "c1":
        c = fc.contact_c1(base, fps, C1["h"], C1["v"], C1["k"] if mp is not None else None, static=static, **(mp or {}))
    elif contact == "c2":
        if prob is None:
            raise ValueError("--contact c2 에는 GEM-X 접촉 값이 필요하다 (gemx_batch.py --save-contact 로 다시 돌리기)")
        c = fc.gemx_contact(prob, fps, C2_THRESHOLD)
    else:
        raise ValueError(f"모르는 판정: {contact}")
    final = s36.fix_trajectory(base, c)[0]
    shift = (final - W)[:, list(HIPS)].mean(1)                     # 몸 전체를 옮긴 양 (모든 관절이 같다)
    assert np.allclose(final - W, shift[:, None], atol=1e-6), "후처리가 몸 전체 이동이 아님"
    return dict(world=final, base=base, raw=W, shift=shift, contact=c, air=~np.asarray(ground, bool), static=static, fps=fps, prob=prob)


def process(gemx_npz, out_dir, mp_npz=None, contact="c1", fingers=False, name=None, skeletons=("mixamo",)):
    """GEM-X npz 파일 → BVH, 관절 npz, 보고 json. 반환: 보고 dict"""
    from s35_export_bvh_gemx import fk_from_bvh, skeleton, write_bvh

    gemx_npz = Path(gemx_npz)
    name = name or gemx_npz.stem
    z = np.load(gemx_npz, allow_pickle=True)
    if "global_body_pose" not in z.files:
        raise ValueError(f"{gemx_npz.name}: 관절 회전(global_body_pose, global_global_orient)이 없어 BVH를 쓸 수 없다. "
                         "관절 위치만 저장한 예전 결과이니 colab/gemx_batch.py 로 다시 돌린다")
    mp = load_mediapipe(z, mp_npz)
    s = solve(z, mp, contact)
    names, par, Rl, offsets, root, spread, Jg = skeleton(z, fingers=fingers)
    shift = s["shift"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bvh = out_dir / f"{name}.bvh"
    write_bvh(bvh, names, par, Rl, offsets, root + shift, int(z["step"]) / float(z["src_fps"]))
    joints = Jg + shift[:, None]
    err = np.linalg.norm(fk_from_bvh(bvh, names) - joints, axis=2) * 1000
    extra = {}
    for kind in skeletons:                                            # 캐릭터에 입히기 쉬운 뼈대 (mocap/retarget.py)
        from retarget import SKELETONS, reduce_skeleton
        rn, rp, rR, ro, keep = reduce_skeleton(names, par, Rl, offsets, SKELETONS[kind])
        path = out_dir / f"{name}_{kind}.bvh"
        write_bvh(path, rn, rp, rR, ro, root + shift, int(z["step"]) / float(z["src_fps"]))
        e = np.linalg.norm(fk_from_bvh(path, rn) - joints[:, keep], axis=2) * 1000
        worst = int(e.max(0).argmax())
        extra[kind] = dict(bvh=path.name, joints=len(rn), roundtrip_err_mean_mm=float(e.mean()), roundtrip_err_max_mm=float(e.max()),
                           worst_joint=rn[worst])
    save = dict(world_mp33=s["world"].astype(np.float32), joints_soma=joints.astype(np.float32), joint_names=np.asarray(names),
                contact=s["contact"], air=s["air"], root_shift=shift.astype(np.float32), src_frames=z["src_frames"], fps=s["fps"])
    if s["prob"] is not None:
        save["contact_prob"] = s["prob"].astype(np.float32)
        save["contact_names"] = z["contact_names"] if "contact_names" in z.files else np.asarray([])
    np.savez_compressed(out_dir / f"{name}_joints.npz", **save)
    hor = np.linalg.norm(shift[:, [0, 2]] - shift[0, [0, 2]], axis=1)
    warnings = []
    if "chunk_starts" in z.files:
        if "shared_shape" in z.files:                                 # gemx_batch.py --shared-shape: 모든 조각이 같은 몸 크기
            warnings.append(f"60초 넘는 영상이라 GEM-X를 조각 {len(z['chunk_starts'])}개로 나눠 돌렸다. 몸 크기는 조각마다 따로 추정하지 않고 "
                            f"하나로 정했다({z['shared_shape']}). 조각 경계에서 자세가 조금 바뀔 수 있다")
        else:
            warnings.append(f"60초 넘는 영상이라 GEM-X를 조각 {len(z['chunk_starts'])}개로 나눠 돌렸다. 조각 경계에서 세계 좌표가 튈 수 있고, "
                            f"조각마다 몸 크기를 따로 추정해 BVH 뼈 길이(평균)와 최대 {spread:.1f}mm, 관절 위치는 최대 {err.max():.1f}mm 다를 수 있다")
    if mp is None and contact == "c1":
        warnings.append("MediaPipe 2D가 없어 C1을 3D 높이·속도만으로 판정했다 (k 없음)")
    if spread > 5 and "chunk_starts" not in z.files:
        warnings.append(f"뼈 길이가 프레임마다 {spread:.1f}mm까지 달라 BVH 오프셋(평균)과 차이가 있다")
    rep = dict(name=name, gemx=str(gemx_npz), mediapipe=str(mp_npz) if mp_npz else None, frames=int(len(root)), fps=s["fps"],
               joints=len(names), fingers=fingers, contact_mode=contact, height_rule=HEIGHT_RULE,
               contact_ratio_left=float(s["contact"][:, 0].mean()), contact_ratio_right=float(s["contact"][:, 1].mean()),
               air_frames=int(s["air"].sum()), static_camera_ratio=float(s["static"].mean()),
               height_shift_cm=[float(shift[:, 1].min() * 100), float(shift[:, 1].max() * 100)],
               horizontal_shift_max_cm=float(hor.max() * 100), offset_spread_mm=float(spread),
               bvh=bvh.name, bvh_kb=round(bvh.stat().st_size / 1024, 1),
               bvh_roundtrip_err_mean_mm=float(err.mean()), bvh_roundtrip_err_max_mm=float(err.max()),
               has_gemx_contact=s["prob"] is not None, skeletons=extra, warnings=warnings)
    for k in ("boxes_from", "filled_frames"):
        if k in z.files:
            v = z[k]
            rep[k] = v.item() if v.ndim == 0 else v.tolist()
    json.dump(rep, open(out_dir / f"{name}_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return rep
