"""
[33단계] 공중 판정 규칙 (c)의 점프 기준을 체공이 있는 새 AIST++ 20시퀀스에서 한 번만 확인한다 (docs/mocap/mocap_jump_confirm.md)

s32_flight_confirm.py의 함수(eval_estimator, summarize, gemx_mp33_dir)를 그대로 부르고 입력 폴더만 바꾼다. s32는 고치지 않는다.
판단은 점프 기준만: 시퀀스별 평균 |추정 상승 − 정답 상승|의 짝 차이 c − N 의 95% 구간 상한 < 0.
점프가 있는 시퀀스가 10개 이상일 때만 판단한다(아니면 보류). 골반 높이는 숫자만 적는다.

입력: data/aist_gt_jump, data/aist_keypoints_jump/fps30, data/gvhmr_out/aist_jump, data/gemx_out/aist_jump
출력: results/capture/jump_confirm.json, jump_confirm.md
사용: python s33_jump_confirm.py
"""
import json
import shutil
import time
from pathlib import Path

import s17_gt_eval as ev
import s22_hybrid as hy
import s32_flight_confirm as fc
from common import DATA_DIR, RESULTS_DIR
from s26_flight_fix import RISE_3D

MIN_JUMP_SEQS = 10
f, fd = fc.f, fc.fd


def write_md(r, path):
    L = ["# 공중 판정 규칙 (c)의 점프 기준 확인: 체공이 있는 새 AIST++ 시퀀스", "",
         f"계획: `docs/mocap/mocap_jump_confirm.md`. 주 규칙 (c) 기준값 {RISE_3D * 100:.0f}cm. 점프 기준만 판단 (c − N 상한 < 0, 점프 있는 시퀀스 {MIN_JUMP_SEQS}개 이상). "
         "숫자는 시퀀스 평균, 짝 차이는 시퀀스 단위 부트스트랩 95% 구간.", "",
         f"평가 {r['n_eval']}개 / 목록 {r['n_listed']}개, 뺀 것: {r['excluded'] or '없음'}", ""]
    for est, s in r["estimators"].items():
        L += [f"## {est} (시퀀스 {s['n']}개, 정답 점프 {s['n_jumps']}개 / 점프 있는 시퀀스 {s['n_jump_seqs']}개)", "",
              "| 규칙 | 점프 오차 시퀀스 평균 [cm] | 점프 오차 전체 [cm] | 점프 치우침 [cm] | 공중 재현율 | 공중 정밀도 | 골반 높이 RMSE [cm] |",
              "|---|---|---|---|---|---|---|"]
        for rule in fc.RULES:
            q, a = s["rules"][rule], s["air"][rule]
            L.append(f"| {rule} | {f(q['jump_seq_mae_cm'], 2)} | {f(q['jump_mae_cm'], 2)} | {f(q['jump_bias_cm'], 2)} | "
                     f"{a['recall']:.2f} | {a['precision']:.2f} | {f(q['height_rmse'], 2)} |")
        v = r["verdict"][est]
        L += ["", f"- 점프 오차 c − N: {fd(s['c_minus_N_jump'])} cm → 판정: {v}",
              f"- 참고 점프 오차 c − none: {fd(s['c_minus_none_jump'])} cm",
              f"- 참고 골반 높이 c − none: {fd(s['c_minus_none_height'])} cm (이번에는 판단하지 않음)",
              f"- 확인: none 규칙과 원래 높이 복원이 같음 {s['none_equals_default']}, 자세 오차 차이 c − none {fd(s['same_pose']['c'], 3)} mm", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def main():
    data, res = DATA_DIR, RESULTS_DIR
    kp_dir, gt_dir = data / "aist_keypoints_jump" / "fps30", data / "aist_gt_jump"
    thr_c = json.load(open(res / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]
    thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])
    listed = (gt_dir / "subset.txt").read_text().split()
    dirs = {"GVHMR": data / "gvhmr_out" / "aist_jump", "GEM-X": data / "gemx_out" / "aist_jump"}
    excluded = {}
    for s in listed:
        npz = s.replace("_cAll_", "_c01_") + ".npz"
        if not (kp_dir / f"{s}.npz").exists():
            excluded[s] = "MediaPipe 키포인트 없음"
        elif len(ev.load_sequence(s, kp_dir, gt_dir)["frames"]) < 30:
            excluded[s] = "MediaPipe 검출 30프레임 미만"
        else:
            for est, d in dirs.items():
                if not (d / npz).exists():
                    excluded[s] = f"{est} 결과 없음"
    seqs = [s for s in listed if s not in excluded]
    print(f"평가 {len(seqs)}개, 뺀 것 {excluded}")
    t0 = time.time()
    r = dict(n_listed=len(listed), n_eval=len(seqs), excluded=excluded, rise_3d_m=RISE_3D, min_jump_seqs=MIN_JUMP_SEQS,
             estimators={}, per_seq={}, verdict={})

    print("[GVHMR]")
    per, air = fc.eval_estimator(seqs, kp_dir, gt_dir, dirs["GVHMR"], thr)
    r["estimators"]["GVHMR"], r["per_seq"]["GVHMR"] = fc.summarize(per, air), per

    print("[GEM-X]")
    tmp = fc.gemx_mp33_dir(dirs["GEM-X"])
    orig = hy.smplx_to_mp33
    try:
        hy.smplx_to_mp33 = lambda J, names: J
        per, air = fc.eval_estimator(seqs, kp_dir, gt_dir, tmp, thr)
    finally:
        hy.smplx_to_mp33 = orig
        shutil.rmtree(tmp, ignore_errors=True)
    r["estimators"]["GEM-X"], r["per_seq"]["GEM-X"] = fc.summarize(per, air), per

    for est, s in r["estimators"].items():
        s.pop("verdict", None)                                           # s32의 판단(높이 기준, 8개)은 이번 실험의 판단이 아니라서 뺌
        if s["n_jump_seqs"] < MIN_JUMP_SEQS:
            r["verdict"][est] = f"보류 (점프 있는 시퀀스 {s['n_jump_seqs']}개 < {MIN_JUMP_SEQS})"
        elif s["c_minus_N_jump"]["ci"][1] < 0:
            r["verdict"][est] = "N보다 좋다 (점프 기준 확인)"
        else:
            r["verdict"][est] = "확인 안 됨 (상한이 0 이상)"
    r["seconds"] = time.time() - t0
    json.dump(r, open(res / "capture" / "jump_confirm.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(r, res / "capture" / "jump_confirm.md")
    print(Path(res / "capture" / "jump_confirm.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
