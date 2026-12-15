"""
[추가 실험 Y] GEM-X 결과(npz)를 BVH로 내보낸다 (최종 캡처 파이프라인 = GEM-X + 높이 복원 + 공중 규칙 c)

s25_export_bvh.py(GVHMR, SMPL-X 22관절)와 같은 방법이고 뼈대만 다르다: GEM-X가 쓰는 SOMA 77관절 그대로.
  npz의 회전(global_global_orient 1개 + global_body_pose 76개, 축각)과 joints_global 로 뼈 오프셋을 역산한다 (s25의 설명 참고).
  부모 관계는 관절 이름으로 짰고, 역산한 오프셋이 모든 프레임에서 같은지(표준편차)로 맞게 짰는지 확인한다.
  계획과 결과: docs/mocap/mocap_extension.md 의 Y

세 가지 버전 (관절 회전은 모두 같고 골반 위치만 다르다)
  raw            : GEM-X 세계 좌표 그대로
  height         : 골반의 수직 위치만 높이 복원 값으로 (닿음 판정은 GEM-X 관절의 화면 투영, 공중 판정은 규칙 c = s26의 height_with_rule)
  height_footfix : height + 발 미끄러짐 보정 (s36의 F1: 디딘 발이 안 움직이게 골반의 수평 이동을 고침). 최종 캡처 파이프라인의 출력

사용: python s35_export_bvh_gemx.py --check          # data/gemx_out 전부 → data/bvh_out_gemx/, 왕복 오차 → results/capture/bvh_gemx_roundtrip.md
      python s35_export_bvh_gemx.py --no-fingers     # 손가락 관절을 빼고 손목까지만 (파일이 절반 아래로 줄어듦)
좌표: y 위, 단위 cm, 30fps
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DATA_DIR, RESULTS_DIR
from k2_kimodo_to_mediapipe import SOMA77
from s18_hmr_to_mediapipe import project
from s25_export_bvh import euler_zyx, euler_zyx_to_mat, read_bvh, rodrigues
from s28_gemx_to_mediapipe import soma_names_to_mp33

HIPS = [23, 24]            # MediaPipe 번호 (높이 복원이 쓰는 엉덩이 중심)
FLIGHT_RULE = "c"
END_CM = 1.0               # 자식이 없는 관절에 붙이는 끝 마디 길이 (BVH 형식상 필요, 뜻은 없음)


def soma_parents(names):
    """관절 이름 → 부모 번호. 목록에서 바로 앞 관절이 부모이고, 갈라지는 곳만 따로 적는다"""
    branch = {"Spine1": "Hips", "LeftLeg": "Hips", "RightLeg": "Hips", "LeftShoulder": "Chest", "RightShoulder": "Chest",
              "HeadEnd": "Head", "Jaw": "Head", "LeftEye": "Head", "RightEye": "Head"}
    out = []
    for i, n in enumerate(names):
        if n == "Hips":
            out.append(-1)
        elif n in branch:
            out.append(names.index(branch[n]))
        elif "Hand" in n and n.endswith("1") and not n.endswith("Hand"):     # 손가락 첫 마디는 손에 붙는다
            out.append(names.index(n[:n.index("Hand") + 4]))
        else:
            out.append(i - 1)
    return out


def skeleton(z, fingers=True):
    """npz → 관절 이름, 부모, 부모 기준 회전 (T,J,3,3), 오프셋 (J,3), 골반 위치 (T,3), 오프셋의 프레임 간 표준편차 최대[mm], 관절 위치"""
    names = [str(n) for n in z["joint_names"]]
    assert names == SOMA77, "관절 순서가 SOMA 77관절과 다름"
    par = soma_parents(names)
    aa = np.concatenate([z["global_global_orient"][:, None], z["global_body_pose"].reshape(len(z["global_body_pose"]), -1, 3)], 1)
    R = rodrigues(aa)
    Jg = z["joints_global"].astype(np.float64)
    G = [None] * len(names)
    offsets, spread = np.zeros((len(names), 3)), 0.0
    for j in range(len(names)):
        if par[j] < 0:
            G[j] = R[:, j]
            continue
        G[j] = G[par[j]] @ R[:, j]
        local = np.einsum("tji,tj->ti", G[par[j]], Jg[:, j] - Jg[:, par[j]])
        offsets[j] = local.mean(0)
        spread = max(spread, float(local.std(0).max() * 1000))
    keep = list(range(len(names)))
    if not fingers:
        keep = [j for j in keep if not ("Hand" in names[j] and not names[j].endswith("Hand"))]
        new = {j: i for i, j in enumerate(keep)}
        par = [-1 if par[j] < 0 else new[par[j]] for j in keep]
        names = [names[j] for j in keep]
    return names, par, R[:, keep], offsets[keep], Jg[:, 0].copy(), spread, Jg[:, keep]


def gemx_inputs(z):
    """높이 복원에 넣을 것 (s25.gvhmr_inputs 와 같은 꼴): 카메라 방향의 엉덩이 중심 3D, 화면 좌표, fps, 세계 좌표 (MediaPipe 33점 자리)"""
    from s22_hybrid import to_npz_frame, world_to_cam_rot
    names = z["joint_names"]
    fps = float(z["src_fps"]) / int(z["step"])
    C = soma_names_to_mp33(z["joints_incam"], names, y_down=True).astype(np.float64)
    W = soma_names_to_mp33(z["joints_global"], names, y_down=False).astype(np.float64)
    img = project(C, z["K"])[..., :2].astype(np.float64)
    return to_npz_frame(W, world_to_cam_rot(W, C)), img, fps, W


def root_shifts(z):
    """골반을 옮길 양 (T,3) [m] 두 가지와 닿음 여부: 높이 복원만(수직), 높이 복원 + 발 미끄러짐 보정(s36의 F1, 수평도)"""
    from s26_flight_fix import height_with_rule
    from s36_foot_slide import fix_trajectory, world_contact
    seq, img, fps, W = gemx_inputs(z)
    h, contact, _ = height_with_rule(seq, img, fps, FLIGHT_RULE, W)
    shift = np.zeros((len(h), 3))
    shift[:, 1] = h - W[:, HIPS, 1].mean(1)
    Wh = W + shift[:, None]
    return shift, shift + fix_trajectory(Wh, world_contact(Wh, fps))[1], contact


def write_bvh(path, names, par, R, offsets, root_pos, frame_time, scale=100.0):
    children = [[j for j, p in enumerate(par) if p == i] for i in range(len(names))]
    lines, order = ["HIERARCHY"], []

    def joint(j, depth):
        order.append(j)
        pad = "  " * depth
        o = offsets[j] * scale
        ch = "Xposition Yposition Zposition Zrotation Yrotation Xrotation" if par[j] < 0 else "Zrotation Yrotation Xrotation"
        lines.extend([f"{pad}{'ROOT' if par[j] < 0 else 'JOINT'} {names[j]}", pad + "{", f"{pad}  OFFSET {o[0]:.5f} {o[1]:.5f} {o[2]:.5f}",
                      f"{pad}  CHANNELS {6 if par[j] < 0 else 3} {ch}"])
        for c in children[j]:
            joint(c, depth + 1)
        if not children[j]:
            n = np.linalg.norm(offsets[j])
            e = offsets[j] / n * END_CM / 100 * scale if n > 1e-9 else np.array([0.0, END_CM / 100 * scale, 0.0])
            lines.extend([f"{pad}  End Site", pad + "  {", f"{pad}    OFFSET {e[0]:.5f} {e[1]:.5f} {e[2]:.5f}", pad + "  }"])
        lines.append(pad + "}")

    joint(0, 0)
    eul = euler_zyx(R)[:, order]
    data = np.concatenate([root_pos * scale, eul.reshape(len(eul), -1)], 1)
    lines.extend(["MOTION", f"Frames: {len(data)}", f"Frame Time: {frame_time:.6f}"])
    lines.extend(" ".join(f"{v:.4f}" for v in row) for row in data)
    Path(path).write_text("\n".join(lines) + "\n")


def fk_from_bvh(path, want, scale=100.0):
    """BVH → 관절 위치 (T,J,3) [m], want 순서 (확인용. 파일을 읽는 것은 s25.read_bvh)"""
    names, parents, offsets, data, _ = read_bvh(path)
    T = len(data)
    R = euler_zyx_to_mat(data[:, 3:].reshape(T, len(names), 3))
    G, J = [None] * len(names), [None] * len(names)
    for k in range(len(names)):
        if parents[k] < 0:
            G[k], J[k] = R[:, k], data[:, :3]
        else:
            G[k] = G[parents[k]] @ R[:, k]
            J[k] = J[parents[k]] + np.einsum("tij,j->ti", G[parents[k]], offsets[k])
    J = np.stack(J, 1) / scale
    return J[:, [names.index(n) for n in want]]


TAGS = ["raw", "height", "height_footfix"]


def export_one(src, dst_dir, check, fingers=True):
    z = np.load(src)
    names, par, R, offsets, root, spread, Jg = skeleton(z, fingers)
    sh_h, sh_f, contact = root_shifts(z)
    frame_time = int(z["step"]) / float(z["src_fps"])
    info = dict(name=src.stem, frames=int(len(root)), joints=len(names), offset_spread_mm=spread, air_frames=int((~contact).sum()),
                height_shift_cm=[float(sh_h[:, 1].min() * 100), float(sh_h[:, 1].max() * 100)],
                footfix_shift_cm=float(np.linalg.norm((sh_f - sh_h)[:, [0, 2]], axis=1).max() * 100))
    dst_dir.mkdir(parents=True, exist_ok=True)
    for tag, sh in zip(TAGS, (np.zeros_like(sh_h), sh_h, sh_f)):
        path = dst_dir / f"{src.stem}_gemx_{tag}.bvh"
        write_bvh(path, names, par, R, offsets, root + sh, frame_time)
        info[f"kb_{tag}"] = round(path.stat().st_size / 1024, 1)
        if check:
            err = np.linalg.norm(fk_from_bvh(path, names) - (Jg + sh[:, None]), axis=2) * 1000
            info[f"err_mean_mm_{tag}"], info[f"err_max_mm_{tag}"] = float(err.mean()), float(err.max())
    return info


def write_md(rows, path):
    L = ["# GEM-X BVH 왕복 오차 (s35_export_bvh_gemx.py --check)", "",
         "BVH 파일을 다시 읽어 순운동학으로 구한 관절 위치와 GEM-X의 joints_global의 거리 [mm]. SOMA 뼈대 그대로. "
         f"height는 골반 수직 위치를 높이 복원(규칙 {FLIGHT_RULE}) 값으로, height_footfix는 거기에 발 미끄러짐 보정(s36의 F1)으로 수평 위치도 옮긴 버전이고, "
         "각각 같은 만큼 옮긴 joints_global과 비교했다.", ""]
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        L += [f"## {split} ({len(sub)}개, {sum(r['frames'] for r in sub)}프레임, 관절 {sub[0]['joints']}개)", "",
              "| 파일 | 프레임 | 오프셋 표준편차 최대 [mm] | raw 최대 | height 최대 | height_footfix 최대 | 공중 판정 프레임 | 높이 이동 범위 [cm] | 발 보정이 수평으로 옮긴 최대 [cm] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in sub:
            L.append(f"| {r['name']} | {r['frames']} | {r['offset_spread_mm']:.4f} | {r['err_max_mm_raw']:.4f} | {r['err_max_mm_height']:.4f} | "
                     f"{r['err_max_mm_height_footfix']:.4f} | {r['air_frames']} | {r['height_shift_cm'][0]:+.1f} ~ {r['height_shift_cm'][1]:+.1f} | {r['footfix_shift_cm']:.0f} |")
        L += ["", f"- 최대 오차의 최댓값 {max(r[f'err_max_mm_{t}'] for r in sub for t in TAGS):.4f}mm, 평균 오차의 최댓값 {max(r[f'err_mean_mm_{t}'] for r in sub for t in TAGS):.4f}mm, "
                  f"오프셋 표준편차의 최댓값 {max(r['offset_spread_mm'] for r in sub):.4f}mm, 파일 크기 합계 {sum(r[f'kb_{t}'] for r in sub for t in TAGS) / 1024:.1f}MB (세 버전)", ""]
    Path(path).write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DATA_DIR / "gemx_out")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "bvh_out_gemx")
    ap.add_argument("--no-fingers", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", default=None, help="경로에 이 글자가 들어간 npz만")
    args = ap.parse_args()
    rows = []
    for src in sorted(args.src.rglob("*.npz")):
        rel = src.relative_to(args.src)
        if args.only and args.only not in str(rel):
            continue
        info = export_one(src, args.out / rel.parent, args.check, not args.no_fingers)
        info["split"] = str(rel.parent)
        rows.append(info)
        print(f"{rel}  {info['frames']}프레임  오프셋 표준편차 {info['offset_spread_mm']:.4f}mm" +
              (f"  왕복 오차 최대 {max(info[f'err_max_mm_{t}'] for t in TAGS):.4f}mm" if args.check else ""))
    if args.check and rows:
        out = RESULTS_DIR / "capture"
        (out / "bvh_gemx_roundtrip.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        write_md(rows, out / "bvh_gemx_roundtrip.md")
        print("저장:", out / "bvh_gemx_roundtrip.md")


if __name__ == "__main__":
    main()
