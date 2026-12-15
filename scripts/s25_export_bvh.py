"""
[추가 실험 B] GVHMR 결과(npz)를 BVH 모션 파일로 내보낸다 → Blender, Unity Humanoid, 리타게팅 도구에서 바로 쓸 수 있다

왜: 지금까지의 출력(Unity CSV)은 관절 '위치'만 있다. 다른 캐릭터에 동작을 옮기려면 관절 '회전'이 필요하다.
    GVHMR은 SMPL-X 몸 모델의 관절 회전을 이미 주므로(npz의 global_global_orient, global_body_pose) 그것을 BVH로 옮겨 적는다.
    계획과 결과: docs/mocap/mocap_extension.md 의 B

BVH가 담는 것
  HIERARCHY : 뼈대. 관절마다 '부모 관절에서 이 관절까지의 벡터'(OFFSET, 쉬는 자세 기준)
  MOTION    : 프레임마다 골반의 위치 3개 + 관절 22개의 회전 3개씩 (부모 기준, 오일러 각)

뼈 오프셋을 SMPL-X 파일 없이 구하는 법
  순운동학(FK): 관절의 세계 방향 G[j] = G[부모] @ R[j],  관절 위치 J[j] = J[부모] + G[부모] @ offset[j]
  → offset[j] = G[부모]^T @ (J[j] - J[부모]).  J는 npz의 joints_global 이고 R은 npz의 회전이므로 둘 다 이미 있다.
  몸의 모양(뼈 길이)은 영상 내내 같으므로 이 값은 모든 프레임에서 같아야 한다 → 프레임 평균을 쓰고 표준편차를 확인값으로 남긴다.

두 가지 버전
  raw    : GVHMR 세계 좌표 그대로
  height : 골반의 수직 위치만 내 높이 복원 값으로 바꾼 것 (s22의 Ga2: GVHMR 관절을 화면에 투영한 2D로 닿음·공중 높이 판정)
           공중 판정 규칙은 --flight-rule 로 바꿔 볼 수 있다 (기본 none = 고치지 않음. 실험 X에서 채택된 규칙은 없고 c는 탐색 결과. docs/mocap/mocap_extension.md 의 X)
           바닥이 y=0이 된다. 수평 이동과 회전은 raw와 같다.

확인 (--check): 쓴 파일을 다시 읽어 FK로 22관절 위치를 계산하고 원래 joints_global과 비교 (왕복 오차, 기준 1mm 미만)

사용: python s25_export_bvh.py                 # data/gvhmr_out 전부 → data/bvh_out/<split>/.../<이름>_{raw,height}.bvh
      python s25_export_bvh.py --check         # 위 + 왕복 오차를 results/capture/bvh_roundtrip.md, .json 에 저장
      python s25_export_bvh.py --tpose-frame   # 맨 앞에 회전 0인 프레임(T자 자세) 하나를 넣음 (리타게팅 도구가 기준 자세로 쓸 때)
좌표: y 위, 단위 cm (--unit m 이면 미터), 30fps (GVHMR에 넣은 프레임 간격)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DATA_DIR, RESULTS_DIR
from s18_hmr_to_mediapipe import project, smplx_to_mp33

# SMPL-X 몸 22관절의 부모 번호 (npz의 joint_names 앞 22개와 같은 순서)
PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
NAMES = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
         "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
         "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"]
# 끝 마디: 자식이 없는 관절에 붙이는 점 (모양 표시용). 값 = npz 관절 이름들의 평균 위치
END_SITE = {"left_foot": ["left_big_toe"], "right_foot": ["right_big_toe"], "head": ["left_eye", "right_eye"],
            "left_wrist": ["left_middle1"], "right_wrist": ["right_middle1"]}
CHILDREN = [[j for j, p in enumerate(PARENT) if p == i] for i in range(22)]
HIPS = [23, 24]   # MediaPipe 번호 (높이 복원이 쓰는 엉덩이 중심)


# ------------------------------------------------------------------ 회전
def rodrigues(a):
    """축각 벡터 (...,3) → 회전 행렬 (...,3,3)"""
    a = np.asarray(a, np.float64)
    th = np.linalg.norm(a, axis=-1, keepdims=True)
    k = a / np.maximum(th, 1e-12)
    K = np.zeros(a.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def euler_zyx(R):
    """R = Rz(z) @ Ry(y) @ Rx(x) 가 되는 각도 [도]. 반환 (...,3) = z, y, x (BVH 채널 순서 Zrotation Yrotation Xrotation)"""
    sy = np.clip(-R[..., 2, 0], -1.0, 1.0)
    y = np.arcsin(sy)
    lock = np.abs(sy) > 1 - 1e-9                       # y가 ±90도면 z와 x가 구분되지 않음 → x를 0으로 두고 z에 몰아 줌
    z = np.where(lock, np.arctan2(-R[..., 0, 1], R[..., 1, 1]), np.arctan2(R[..., 1, 0], R[..., 0, 0]))
    x = np.where(lock, 0.0, np.arctan2(R[..., 2, 1], R[..., 2, 2]))
    return np.degrees(np.stack([z, y, x], -1))


def euler_zyx_to_mat(e):
    z, y, x = [np.radians(e[..., i]) for i in range(3)]
    cz, sz, cy, sy, cx, sx = np.cos(z), np.sin(z), np.cos(y), np.sin(y), np.cos(x), np.sin(x)
    R = np.empty(e.shape[:-1] + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -sy, cy * sx, cy * cx
    return R


def fk(R_local, offsets, root_pos):
    """R_local (T,22,3,3), offsets (22,3), root_pos (T,3) → 관절 위치 (T,22,3), 세계 방향 (T,22,3,3)"""
    T = len(R_local)
    G = np.empty((T, 22, 3, 3))
    J = np.empty((T, 22, 3))
    G[:, 0], J[:, 0] = R_local[:, 0], root_pos
    for j in range(1, 22):
        p = PARENT[j]
        G[:, j] = G[:, p] @ R_local[:, j]
        J[:, j] = J[:, p] + np.einsum("tij,j->ti", G[:, p], offsets[j])
    return J, G


# ------------------------------------------------------------------ npz → 뼈대와 동작
def skeleton_from_npz(z):
    """npz에서 회전, 뼈 오프셋, 끝 마디, 골반 위치를 구한다. 오프셋의 프레임 간 표준편차 최댓값[mm]도 돌려준다"""
    names = [str(n) for n in z["joint_names"]]
    assert names[:22] == NAMES, "관절 순서가 SMPL-X 몸 22관절과 다름"
    aa = np.concatenate([z["global_global_orient"][:, None], z["global_body_pose"].reshape(-1, 21, 3)], 1)
    R = rodrigues(aa)                                              # (T,22,3,3) 부모 기준 회전 (골반은 세계 기준)
    Jg = z["joints_global"].astype(np.float64)
    G = [R[:, 0]]
    for j in range(1, 22):
        G.append(G[PARENT[j]] @ R[:, j])
    offsets, spread = np.zeros((22, 3)), 0.0
    for j in range(1, 22):
        local = np.einsum("tji,tj->ti", G[PARENT[j]], Jg[:, j] - Jg[:, PARENT[j]])   # G^T @ (자식 - 부모)
        offsets[j] = local.mean(0)
        spread = max(spread, float(local.std(0).max() * 1000))
    ends = {}
    for jn, tips in END_SITE.items():
        j = NAMES.index(jn)
        tip = Jg[:, [names.index(t) for t in tips]].mean(1)
        ends[j] = np.einsum("tji,tj->ti", G[j], tip - Jg[:, j]).mean(0)
    return R, offsets, ends, Jg[:, 0].copy(), spread


def gvhmr_inputs(z):
    """높이 복원에 넣을 것: 카메라 방향의 엉덩이 중심 3D, 화면 좌표(GVHMR 관절의 투영), fps, 세계 좌표 (모두 MediaPipe 33점 자리)"""
    from s22_hybrid import to_npz_frame, world_to_cam_rot
    names = z["joint_names"]
    fps = float(z["src_fps"]) / int(z["step"])
    C = smplx_to_mp33(z["joints_incam"], names).astype(np.float64)
    W = smplx_to_mp33(z["joints_global"], names).astype(np.float64)
    img = project(C, z["K"])[..., :2].astype(np.float64)
    return to_npz_frame(W, world_to_cam_rot(W, C)), img, fps, W


def recovered_height(z, rule="none"):
    """내 높이 복원(s22의 Ga2)으로 구한 프레임별 엉덩이 중심 높이 [m]와, GVHMR 세계 좌표의 엉덩이 중심 높이. 바닥이 0
    rule: 공중 판정을 고치는 규칙 (s26_flight_fix.py, 실험 X). "none"이면 고치기 전 그대로"""
    from s26_flight_fix import height_with_rule   # pandas가 필요한 motion_post를 여기서만 불러온다
    seq, img, fps, W = gvhmr_inputs(z)
    h, contact, _ = height_with_rule(seq, img, fps, rule, W)
    return h, W[:, HIPS, 1].mean(1), contact


# ------------------------------------------------------------------ BVH 쓰기·읽기
def write_bvh(path, R_local, offsets, ends, root_pos, frame_time, scale=100.0, tpose_frame=False):
    lines = ["HIERARCHY"]

    def joint(j, depth):
        pad = "  " * depth
        lines.append(f"{pad}{'ROOT' if j == 0 else 'JOINT'} {NAMES[j]}")
        lines.append(pad + "{")
        o = offsets[j] * scale
        lines.append(f"{pad}  OFFSET {o[0]:.5f} {o[1]:.5f} {o[2]:.5f}")
        ch = "Xposition Yposition Zposition Zrotation Yrotation Xrotation" if j == 0 else "Zrotation Yrotation Xrotation"
        lines.append(f"{pad}  CHANNELS {6 if j == 0 else 3} {ch}")
        for c in CHILDREN[j]:
            joint(c, depth + 1)
        if not CHILDREN[j]:
            e = ends[j] * scale
            lines.extend([f"{pad}  End Site", pad + "  {", f"{pad}    OFFSET {e[0]:.5f} {e[1]:.5f} {e[2]:.5f}", pad + "  }"])
        lines.append(pad + "}")

    joint(0, 0)
    order = bvh_order()
    eul = euler_zyx(R_local)[:, order]                              # (T,22,3) BVH에 나오는 관절 순서로
    pos = root_pos * scale
    if tpose_frame:
        eul = np.concatenate([np.zeros_like(eul[:1]), eul])
        pos = np.concatenate([pos[:1], pos])
    data = np.concatenate([pos, eul.reshape(len(eul), -1)], 1)
    lines += ["MOTION", f"Frames: {len(data)}", f"Frame Time: {frame_time:.6f}"]
    lines += [" ".join(f"{v:.4f}" for v in row) for row in data]
    Path(path).write_text("\n".join(lines) + "\n")


def bvh_order():
    """BVH 파일에 관절이 나오는 순서 (깊이 우선). 채널도 이 순서로 적힌다"""
    out = []

    def walk(j):
        out.append(j)
        for c in CHILDREN[j]:
            walk(c)

    walk(0)
    return out


def read_bvh(path):
    """내가 쓴 형식의 BVH를 다시 읽는다 (확인용). 반환: 관절 이름, 부모, 오프셋, 프레임별 값 (T, 3 + 3*관절 수), 프레임 간격"""
    names, parents, offsets, stack = [], [], [], []
    lines = Path(path).read_text().split("\n")
    i, in_end = 0, False
    while not lines[i].startswith("MOTION"):
        tok = lines[i].split()
        if tok and tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
            stack.append(len(names) - 1)
        elif tok and tok[0] == "End":
            in_end = True
        elif tok and tok[0] == "OFFSET" and not in_end:
            offsets.append([float(v) for v in tok[1:4]])
        elif tok and tok[0] == "}":
            if in_end:
                in_end = False
            else:
                stack.pop()
        i += 1
    n = int(lines[i + 1].split()[1])
    dt = float(lines[i + 2].split()[2])
    data = np.array([[float(v) for v in ln.split()] for ln in lines[i + 3:i + 3 + n]])
    return names, parents, np.array(offsets), data, dt


def fk_from_bvh(path, scale=100.0):
    """BVH → 22관절 위치 (T,22,3) [m], NAMES 순서"""
    names, parents, offsets, data, _ = read_bvh(path)
    T = len(data)
    R = euler_zyx_to_mat(data[:, 3:].reshape(T, len(names), 3))
    G, J = [None] * len(names), [None] * len(names)
    for k in range(len(names)):
        if parents[k] < 0:
            G[k], J[k] = R[:, k], data[:, :3]
        else:
            p = parents[k]
            G[k] = G[p] @ R[:, k]
            J[k] = J[p] + np.einsum("tij,j->ti", G[p], offsets[k])
    J = np.stack(J, 1) / scale
    return J[:, [names.index(n) for n in NAMES]]


# ------------------------------------------------------------------ 실행
def export_one(src, dst_dir, scale, tpose_frame, check, rule="none"):
    z = np.load(src)
    R, offsets, ends, root, spread = skeleton_from_npz(z)
    frame_time = int(z["step"]) / float(z["src_fps"])
    h_new, h_old, contact = recovered_height(z, rule)
    root_h = root.copy()
    root_h[:, 1] += h_new - h_old
    Jg = z["joints_global"][:, :22].astype(np.float64)
    info = dict(name=src.stem, frames=int(len(root)), offset_spread_mm=spread, air_frames=int((~contact).sum()),
                height_shift_cm=[float((h_new - h_old).min() * 100), float((h_new - h_old).max() * 100)])
    dst_dir.mkdir(parents=True, exist_ok=True)
    for tag, pos, target in (("raw", root, Jg), ("height", root_h, Jg + (root_h - root)[:, None])):
        path = dst_dir / f"{src.stem}_{tag}.bvh"
        write_bvh(path, R, offsets, ends, pos, frame_time, scale, tpose_frame)
        info[f"kb_{tag}"] = round(path.stat().st_size / 1024, 1)
        if check:
            back = fk_from_bvh(path, scale)[1 if tpose_frame else 0:]
            err = np.linalg.norm(back - target, axis=2) * 1000
            info[f"err_mean_mm_{tag}"], info[f"err_max_mm_{tag}"] = float(err.mean()), float(err.max())
    return info


def write_md(rows, path):
    aist = [r for r in rows if r["split"] == "aist"]
    L = ["# BVH 왕복 오차 (s25_export_bvh.py --check)", "",
         "BVH 파일을 다시 읽어 순운동학으로 구한 22관절 위치와 GVHMR의 joints_global의 거리 [mm]. "
         "height는 골반 수직 위치를 높이 복원 값으로 바꾼 버전이고, 같은 만큼 옮긴 joints_global과 비교했다.", ""]
    for title, sub in (("AIST++ 30시퀀스", aist), ("발차기 영상", [r for r in rows if r["split"] != "aist"])):
        if not sub:
            continue
        L += [f"## {title} ({len(sub)}개, {sum(r['frames'] for r in sub)}프레임)", "",
              "| 파일 | 프레임 | 오프셋 표준편차 최대 [mm] | raw 평균 | raw 최대 | height 평균 | height 최대 | 공중 판정 프레임 | 높이 이동 범위 [cm] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in sub:
            L.append(f"| {r['split']}/{r['name']} | {r['frames']} | {r['offset_spread_mm']:.4f} | {r['err_mean_mm_raw']:.4f} | "
                     f"{r['err_max_mm_raw']:.4f} | {r['err_mean_mm_height']:.4f} | {r['err_max_mm_height']:.4f} | "
                     f"{r['air_frames']} | {r['height_shift_cm'][0]:+.1f} ~ {r['height_shift_cm'][1]:+.1f} |")
        worst = max(max(r["err_max_mm_raw"], r["err_max_mm_height"]) for r in sub)
        L += ["", f"- 최대 오차의 최댓값 {worst:.4f}mm, 오프셋 표준편차의 최댓값 {max(r['offset_spread_mm'] for r in sub):.4f}mm, "
                  f"파일 크기 합계 {sum(r['kb_raw'] + r['kb_height'] for r in sub) / 1024:.1f}MB (두 버전)", ""]
    Path(path).write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DATA_DIR / "gvhmr_out")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "bvh_out")
    ap.add_argument("--unit", choices=["cm", "m"], default="cm")
    ap.add_argument("--tpose-frame", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--flight-rule", default="none", choices=["none", "a", "b", "c", "ab", "N"],
                    help="높이 복원의 공중 판정 규칙 (s26, 실험 X). 기본 none = 고치지 않음 (채택된 규칙이 없다)")
    ap.add_argument("--only", default=None, help="경로에 이 글자가 들어간 npz만")
    args = ap.parse_args()
    scale = 100.0 if args.unit == "cm" else 1.0
    rows = []
    for src in sorted(args.src.rglob("*.npz")):
        rel = src.relative_to(args.src)
        if args.only and args.only not in str(rel):
            continue
        info = export_one(src, args.out / rel.parent, scale, args.tpose_frame, args.check, args.flight_rule)
        info["split"] = str(rel.parent)
        rows.append(info)
        msg = f"{rel}  {info['frames']}프레임  오프셋 표준편차 {info['offset_spread_mm']:.4f}mm"
        if args.check:
            msg += f"  왕복 오차 최대 raw {info['err_max_mm_raw']:.4f} / height {info['err_max_mm_height']:.4f}mm"
        print(msg)
    if args.check and rows:
        out = RESULTS_DIR / "capture"
        out.mkdir(parents=True, exist_ok=True)
        (out / "bvh_roundtrip.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        write_md(rows, out / "bvh_roundtrip.md")
        print("저장:", out / "bvh_roundtrip.md")


if __name__ == "__main__":
    main()
