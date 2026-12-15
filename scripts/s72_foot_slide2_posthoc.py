"""
[72단계, 사후] 발 미끄러짐 줄이기 2의 가장 좋은 설정을 발차기 영상에 적용하고 BVH 예시를 만든다 (docs/mocap/mocap_foot_slide2.md의 사후)

1. 발차기 31개 영상 (data/gemx_out의 train, test, test2): 정답이 없으므로 정답 없이 볼 수 있는 값만 base, F1, 고른 설정으로 비교한다.
   - 디딘 발 속도: C1 판정(base에서 한 번 구해 모든 비교 대상에 같이 씀)으로 디딤인 프레임의 발목 세계 수평 속도 평균 [cm/s].
     s36 판정으로 디딤인 프레임의 값도 같이 적는다.
   - 바닥 뚫림: 뒤꿈치·발끝 4점 중 가장 낮은 점의 바닥 아래 깊이 평균 [cm], 1cm 넘게 뚫린 프레임 비율 (MediaPipe 검출 프레임).
   - 골반 경로 범위: 골반 수평 위치의 x, z 범위 중 큰 값 [cm].
   - 고정 카메라 구간 비율 (s70_foot_contact.static_frames).
   MediaPipe 2D는 data/raw_keypoints, test_keypoints, test2_keypoints (같은 하위 폴더, 같은 파일 이름), 프레임 번호 = src_frames // step.
2. BVH 예시: s35_export_bvh_gemx.py와 같은 뼈대·쓰기·FK 왕복 확인(skeleton, write_bvh, fk_from_bvh를 import).
   골반 위치 = GEM-X 세계 좌표 + 높이 복원(규칙 c) + 고른 설정의 수평 이동. → results/bvh/foot_slide2/

사용: python s72_foot_slide2_posthoc.py --variant O1 --bvh-aist gBR_sBM_c01_d04_mBR0_ch01 --bvh-kick test/front_kick/<이름>
결과: results/capture/foot_slide2_kicks.json, .md, results/bvh/foot_slide2/*.bvh, roundtrip.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import s22_hybrid as hy
import s36_foot_slide as s36
import s70_foot_contact as fc
import s70_traj_opt as to
from common import DATA_DIR, RESULTS_DIR
from s18_hmr_to_mediapipe import project
from s26_flight_fix import height_with_rule
from s28_gemx_to_mediapipe import SPLIT_DIR, soma_names_to_mp33
from s35_export_bvh_gemx import fk_from_bvh, skeleton, write_bvh

TUNE = RESULTS_DIR / "capture" / "foot_slide2_tune.json"


def mp_for(z, kp_path):
    """GEM-X 프레임마다의 MediaPipe 2D (T,33,2), 가시도, 검출 여부"""
    k = np.load(kp_path, allow_pickle=True)
    idx = (z["src_frames"] // int(z["step"])) if "src_frames" not in k.files else np.searchsorted(k["src_frames"], z["src_frames"])
    im = k["image"].astype(np.float64)
    idx = np.clip(idx, 0, len(im) - 1)
    det = np.isin(idx, np.unique(k["data"][:, 0]).astype(int))
    return dict(img=im[idx][..., :2], vis=im[idx][..., 3], det=det)


def worlds_for(z, mp, params, variants):
    """GEM-X npz 하나 → base와 비교 대상의 세계 좌표 (MediaPipe 33관절), C1 판정, s36 판정"""
    names = z["joint_names"]
    fps = float(z["src_fps"]) / int(z["step"])
    C = soma_names_to_mp33(z["joints_incam"], names, y_down=True).astype(np.float64)
    W = soma_names_to_mp33(z["joints_global"], names, y_down=False).astype(np.float64)
    R = hy.world_to_cam_rot(W, C)
    img_gx = project(C, z["K"])[..., :2].astype(np.float64)
    h, _, _ = height_with_rule(hy.to_npz_frame(W, R), img_gx, fps, "c", W)
    base = hy.set_pelvis_height(W, h)
    static = fc.static_frames(R)
    p1 = params["c1"]
    c1 = fc.contact_c1(base, fps, p1["h"], p1["v"], p1["k"], static=static, **mp)
    c36 = s36.world_contact(base, fps)
    out = dict(base=base)
    if "F1" in variants:
        out["F1"] = s36.fix_trajectory(base, c36)[0]
    if "C1F1" in variants:
        out["C1F1"] = s36.fix_trajectory(base, c1)[0]
    if "O1" in variants:
        o = params["o1"]
        out["O1"] = to.optimize_path(base, c1, wa=1.0, wb=o["wb"], wc=o["wc"], C=C, R=R, K=z["K"].astype(np.float64), **mp)[0]
    return out, dict(C1=c1, s36=c36), fps, W, static


def contact_speed(Wx, c, fps):
    v = np.linalg.norm(np.diff(Wx[:, list(to.ANKLES)][:, :, [0, 2]], axis=0), axis=2) * fps * 100
    m = c[1:] & c[:-1]
    return float(v[m].mean()) if m.sum() >= 10 else None


def kicks(params, variants):
    rows = []
    for split in ("train", "test", "test2"):
        for src in sorted((DATA_DIR / "gemx_out" / split).rglob("*.npz")):
            rel = src.relative_to(DATA_DIR / "gemx_out" / split)
            kp = DATA_DIR / SPLIT_DIR[split] / rel
            if not kp.exists():
                print(f"[없음] MediaPipe {kp}")
                continue
            z = np.load(src)
            mp = mp_for(z, kp)
            worlds, cs, fps, _, static = worlds_for(z, mp, params, variants)
            r = dict(split=split, name=str(rel), frames=int(len(z["src_frames"])), static_ratio=float(static.mean()),
                     contact_ratio_c1=float(cs["C1"].mean()), contact_ratio_s36=float(cs["s36"].mean()), variants={})
            for v, Wx in worlds.items():
                low = Wx[mp["det"]][:, [29, 30, 31, 32], 1].min(1)
                depth = np.maximum(0, -low) * 100
                pel = Wx[:, list(to.HIPS)].mean(1)[:, [0, 2]]
                r["variants"][v] = dict(speed_c1=contact_speed(Wx, cs["C1"], fps), speed_s36=contact_speed(Wx, cs["s36"], fps),
                                        pen_depth=float(depth.mean()), pen_frac=float((depth > 1).mean()), path_range=float(np.ptp(pel, axis=0).max() * 100))
            rows.append(r)
            print(f"[발차기] {split}/{rel}: " + ", ".join(f"{v} {x['speed_c1'] or float('nan'):.1f}cm/s 범위 {x['path_range']:.0f}cm" for v, x in r["variants"].items()), flush=True)
    return rows


def bvh(params, variant, items):
    out_dir = RESULTS_DIR / "bvh" / "foot_slide2"
    out_dir.mkdir(parents=True, exist_ok=True)
    info = []
    for src, kp in items:
        z = np.load(src)
        mp = mp_for(z, kp)
        worlds, _, fps, W, _ = worlds_for(z, mp, params, [variant])
        names, par, R, offsets, root, spread, Jg = skeleton(z, fingers=False)
        shift = (worlds[variant] - W)[:, list(to.HIPS)].mean(1)                    # 몸 전체를 옮긴 양 (모든 관절이 같다)
        assert np.allclose(worlds[variant] - W, shift[:, None], atol=1e-9)
        path = out_dir / f"{src.stem}_gemx_{variant}.bvh"
        write_bvh(path, names, par, R, offsets, root + shift, int(z["step"]) / float(z["src_fps"]))
        err = np.linalg.norm(fk_from_bvh(path, names) - (Jg + shift[:, None]), axis=2) * 1000
        info.append(dict(file=path.name, frames=int(len(root)), joints=len(names), offset_spread_mm=spread, err_mean_mm=float(err.mean()),
                         err_max_mm=float(err.max()), kb=round(path.stat().st_size / 1024, 1),
                         horizontal_shift_max_cm=float(np.linalg.norm(shift[:, [0, 2]] - shift[0, [0, 2]], axis=1).max() * 100)))
        print(info[-1])
    json.dump(info, open(out_dir / "roundtrip.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return info


def write_md(rows, variants, bvh_info, path):
    L = ["# 발 미끄러짐 줄이기 2, 사후: 발차기 영상 (s72_foot_slide2_posthoc.py)", "",
         "정답이 없어서 정답 없이 볼 수 있는 값만 적었다. 디딘 발 속도는 base에서 구한 C1 판정(모든 비교 대상에 같은 프레임)의 디딤 프레임, 괄호는 s36 판정의 디딤 프레임. 영상 평균.", ""]
    for split in ("train", "test", "test2", "all"):
        sub = rows if split == "all" else [r for r in rows if r["split"] == split]
        if not sub:
            continue
        mean = lambda v, k: float(np.mean([r["variants"][v][k] for r in sub if r["variants"][v][k] is not None]))   # noqa: E731
        L += [f"## {split} ({len(sub)}개, 고정 카메라 구간 비율 평균 {np.mean([r['static_ratio'] for r in sub]):.2f}, "
              f"디딤 비율 C1 {np.mean([r['contact_ratio_c1'] for r in sub]):.2f} / s36 {np.mean([r['contact_ratio_s36'] for r in sub]):.2f})", "",
              "| 비교 대상 | 디딘 발 속도 [cm/s] | 바닥 뚫림 평균 [cm] | 1cm 넘게 뚫린 비율 | 골반 경로 범위 [cm] |", "|---|---|---|---|---|"]
        for v in variants:
            L.append(f"| {v} | {mean(v, 'speed_c1'):.1f} ({mean(v, 'speed_s36'):.1f}) | {mean(v, 'pen_depth'):.2f} | {mean(v, 'pen_frac'):.3f} | {mean(v, 'path_range'):.0f} |")
        L.append("")
    if bvh_info:
        L += ["## BVH 예시 (results/bvh/foot_slide2/)", "", "| 파일 | 프레임 | 관절 | 오프셋 표준편차 최대 [mm] | 왕복 오차 평균 / 최대 [mm] | 수평 이동 최대 [cm] | 크기 [KB] |",
              "|---|---|---|---|---|---|---|"]
        for b in bvh_info:
            L.append(f"| {b['file']} | {b['frames']} | {b['joints']} | {b['offset_spread_mm']:.4f} | {b['err_mean_mm']:.4f} / {b['err_max_mm']:.4f} | "
                     f"{b['horizontal_shift_max_cm']:.0f} | {b['kb']} |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="O1", choices=["F1", "C1F1", "O1"])
    ap.add_argument("--bvh-aist", default="gBR_sBM_c01_d04_mBR0_ch01")
    ap.add_argument("--bvh-kick", default=None, help="split/클래스/이름 (확장자 없이)")
    ap.add_argument("--kick-rot-root", default=None, help="BVH용: 관절 회전(global_body_pose 등)이 든 발차기 GEM-X npz 폴더. "
                    "저장소의 data/gemx_out 발차기 파일에는 회전이 없어서, 같은 실행의 전체 출력이 있는 저장소 밖 폴더를 준다 (관절 위치가 같은지 확인함)")
    a = ap.parse_args()
    params = json.load(open(TUNE, encoding="utf-8"))
    variants = ["base", "F1"] + ([a.variant] if a.variant != "F1" else [])
    rows = kicks(params, variants)
    items = [(DATA_DIR / "gemx_out" / "aist" / f"{a.bvh_aist}.npz", DATA_DIR / "aist_keypoints" / "fps30" / f"{a.bvh_aist.replace('_c01_', '_cAll_')}.npz")]
    if a.bvh_kick:
        sp, rest = a.bvh_kick.split("/", 1)
        src = DATA_DIR / "gemx_out" / sp / f"{rest}.npz"
        if a.kick_rot_root:
            full = Path(a.kick_rot_root) / sp / f"{rest}.npz"
            za, zb = np.load(full), np.load(src)
            assert np.array_equal(za["src_frames"], zb["src_frames"]) and np.abs(za["joints_global"] - zb["joints_global"]).max() < 1e-6, "관절이 다름"
            src = full
        items.append((src, DATA_DIR / SPLIT_DIR[sp] / f"{rest}.npz"))
    bvh_info = bvh(params, a.variant, items)
    out = RESULTS_DIR / "capture" / "foot_slide2_kicks"
    json.dump(dict(variant=a.variant, rows=rows, bvh=bvh_info), open(out.with_suffix(".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(rows, variants, bvh_info, out.with_suffix(".md"))


if __name__ == "__main__":
    main()
