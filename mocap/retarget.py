"""
SOMA 뼈대 BVH를 캐릭터에 바로 입히기 쉬운 뼈대로 바꾼다 (mocap/postprocess.py가 씀)

GEM-X의 SOMA 몸 모델은 쉬는 자세(모든 회전 0)가 팔을 옆으로 뻗은 T자세이고 앞쪽이 +Z, 위쪽이 +Y다.
Mixamo 캐릭터와 Unity Humanoid, Blender의 BVH 가져오기가 기대하는 것과 같아서 축은 바꾸지 않고 관절 이름과 구성만 바꾼다.

mixamo: Mixamo 이름 (접두사 mixamorig: 없이) 22관절 + 끝 마디.
  SOMA Spine1, Spine2, Chest → Spine, Spine1, Spine2.  Neck1과 Neck2는 Neck 하나로 합친다 (회전을 곱해 넣는다).
  SOMA LeftLeg, LeftShin → LeftUpLeg, LeftLeg (SOMA의 Leg는 허벅지라서 이름이 한 칸씩 밀린다).
  턱, 눈은 뺀다. 손가락은 넣지 않는다.
합친 관절(Neck2)이 있으므로 머리 위치는 원래와 조금 다를 수 있다. postprocess가 그 차이를 재서 보고 파일에 적는다.
"""
import numpy as np

MIXAMO = {                                           # SOMA 이름 → Mixamo 이름. 없는 관절은 빼거나 부모에 합친다
    "Hips": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Chest": "Spine2", "Neck1": "Neck", "Head": "Head", "HeadEnd": "HeadTop_End",
    "LeftShoulder": "LeftShoulder", "LeftArm": "LeftArm", "LeftForeArm": "LeftForeArm", "LeftHand": "LeftHand",
    "RightShoulder": "RightShoulder", "RightArm": "RightArm", "RightForeArm": "RightForeArm", "RightHand": "RightHand",
    "LeftLeg": "LeftUpLeg", "LeftShin": "LeftLeg", "LeftFoot": "LeftFoot", "LeftToeBase": "LeftToeBase", "LeftToeEnd": "LeftToe_End",
    "RightLeg": "RightUpLeg", "RightShin": "RightLeg", "RightFoot": "RightFoot", "RightToeBase": "RightToeBase", "RightToeEnd": "RightToe_End",
}
SKELETONS = {"mixamo": MIXAMO}


def reduce_skeleton(names, par, R, offsets, rename):
    """rename에 있는 관절만 남긴다. 빠진 관절이 중간에 있으면 그 회전을 아래 관절에 곱해 넣는다.
    names (J,), par (J,), R (T,J,3,3) 부모 기준 회전, offsets (J,3) 쉬는 자세에서 부모 기준 위치 [m]
    반환: 새 이름, 새 부모, 새 회전, 새 오프셋, 원래 관절 번호(새 순서)"""
    J = len(names)
    G = [None] * J                                    # 시퀀스의 전역 회전
    rest = np.zeros((J, 3))                           # 쉬는 자세의 전역 위치 (모든 회전 0이라 오프셋 합)
    for j in range(J):
        G[j] = R[:, j] if par[j] < 0 else G[par[j]] @ R[:, j]
        rest[j] = offsets[j] if par[j] < 0 else rest[par[j]] + offsets[j]
    keep = [j for j in range(J) if names[j] in rename]
    if par[keep[0]] >= 0:
        raise ValueError("뿌리 관절이 남아야 한다")

    def kept_parent(j):
        p = par[j]
        while p >= 0 and names[p] not in rename:
            p = par[p]
        return p

    new_par, new_R, new_off = [], [], []
    for j in keep:
        p = kept_parent(j)
        if p < 0:
            new_par.append(-1)
            new_R.append(G[j])
            new_off.append(offsets[j])
        else:
            new_par.append(keep.index(p))
            new_R.append(np.swapaxes(G[p], -1, -2) @ G[j])
            new_off.append(rest[j] - rest[p])        # 쉬는 자세의 전역 회전이 모두 단위 행렬이라 부모 기준 = 전역 차이
    return [rename[names[j]] for j in keep], new_par, np.stack(new_R, 1), np.stack(new_off), keep
