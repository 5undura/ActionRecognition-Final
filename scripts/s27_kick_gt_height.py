"""
[추가 실험 K] 발차기 모션 캡처 정답으로 내 높이 복원 단계만 따로 확인한다 (영상 없이, 정답 3D를 가상 카메라로 투영)

왜: 캡처 정확도 실험(C, H, G)의 정답은 모두 춤(AIST++)이었다. 발차기에서도 높이 복원이 되는지 본다.
    계획과 결과: docs/mocap/mocap_extension.md 의 K

데이터: Kyokushin 가라테 모션 캡처 (Szczęsna, Błaszczyszyn, Pawlyta, Scientific Data 2021, CC0)
        https://doi.org/10.6084/m9.figshare.12315629  Vicon 마커 39개의 3D 궤적(C3D). 영상은 없다.
        전체가 9.2GB zip 하나라서, zip 끝의 목록만 읽고 필요한 파일만 HTTP 부분 요청으로 받는다 (--fetch).
        고르는 규칙(실행 전에 정함): 허공에 찬 조건(E01), 앞차기 S02·상단 돌려차기 S04·뒤돌려차기 S05,
        폴더 이름순으로 앞에서부터 선수 10명, 선수·기술마다 첫 시도(T01) 하나씩 → 최대 30파일

무엇을 재나
  영상이 없으므로 추정기(MediaPipe, GVHMR)는 돌릴 수 없다. 대신
    정답 마커 → 엉덩이·무릎·발목·뒤꿈치·발끝 점 → 가상의 고정 카메라로 투영한 2D + 엉덩이 중심 3D
  를 motion_post.detect_contact, motion_post.height 에 넣는다 (s22의 높이 복원과 같은 호출).
  즉 '3D 자세가 정답일 때 높이 복원 단계가 발차기에서 내는 오차'다. 실제 영상에서의 오차보다 낮게 나온다.
  K0: 2D 잡음 없음.  K1: 2D에 표준편차 5.8px 잡음 (시드 0).  한 가지만 다르다.
  기준(base): 높이 복원 없이 '가장 낮은 발 점을 항상 바닥에' (제공 코드와 같은 생각)

마커 → 점
  엉덩이 관절 중심: 골반 마커 4개(LASI, RASI, LPSI, RPSI)로 골반 좌표축을 만들고 Bell 등(1990)의 비율로 근사
                   (두 ASIS 중점에서 골반 너비의 19% 뒤, 30% 아래, 좌우로 36%)
  무릎 LKNE/RKNE, 발목 LANK/RANK, 뒤꿈치 LHEE/RHEE, 발끝 LTOE/RTOE 는 마커 그대로 (관절 중심이 아니라 피부 위의 점)
  → 높이 지표는 시퀀스 중앙값을 뺀 뒤에 비교하므로(실험 C·G와 같은 정의) 마커와 관절 중심의 일정한 차이는 빠진다.

사용: python s27_kick_gt_height.py --fetch     # 처음 한 번: data/gt_karate/ 에 C3D 받기 (약 130MB)
      python s27_kick_gt_height.py             # 평가 → results/capture/kick_gt_height.json, .md
필요: pip install c3d  (C3D 읽기, 순수 파이썬)
"""
import argparse
import json
import struct
import urllib.request
import zlib
from pathlib import Path

import numpy as np

import motion_post as pp
from common import DATA_DIR, RESULTS_DIR
from s17_gt_eval import bootstrap_ci, height_metrics, lift, runs_min

URL = "https://ndownloader.figshare.com/files/24601187"      # Karate.zip (figshare 12315629)
GT_DIR = DATA_DIR / "gt_karate"
TECH = {"S02": "앞차기 (Mae-Geri)", "S04": "상단 돌려차기 (Mawashi-Geri jodan)", "S05": "뒤돌려차기 (Ushiro-Mawashi-Geri)"}
N_ATHLETES = 10
MARKERS = ["LASI", "RASI", "LPSI", "RPSI", "LKNE", "RKNE", "LANK", "RANK", "LHEE", "RHEE", "LTOE", "RTOE"]
HIPS = [pp.L_HIP, pp.R_HIP]
# 가상 카메라 (계획에서 정함): 정면 4m, 높이 1.2m, 수평으로 봄, 1920×1080, 초점거리 1500px
CAM_DIST, CAM_H, FOCAL, W, H = 4.0, 1.2, 1500.0, 1920, 1080
NOISE_PX = 5.8


# ------------------------------------------------------------------ 받기 (zip에서 필요한 파일만)
def http_range(a, b):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req, timeout=300).read()


def zip_entries():
    """원격 zip의 파일 목록 (이름, 압축 방식, 압축 크기, 헤더 위치). zip64 형식"""
    req = urllib.request.Request(URL, method="GET", headers={"Range": "bytes=0-0"})
    total = int(urllib.request.urlopen(req, timeout=60).headers["Content-Range"].split("/")[1])
    tail = http_range(total - 65536, total - 1)
    j = tail.rfind(b"PK\x06\x07")                              # zip64 목록 끝 위치 표시
    eocd = struct.unpack("<Q", tail[j + 8:j + 16])[0] - (total - len(tail))
    assert tail[eocd:eocd + 4] == b"PK\x06\x06"
    _, cd_size, cd_off = struct.unpack("<QQQ", tail[eocd + 32:eocd + 56])
    cd = http_range(cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csz, usz = struct.unpack("<II", cd[p + 20:p + 28])
        nl, el, cl = struct.unpack("<HHH", cd[p + 28:p + 34])
        off, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode("utf8", "replace")
        extra, q = cd[p + 46 + nl:p + 46 + nl + el], 0
        while q < len(extra):                                  # 4GB를 넘는 값은 덧붙은 칸(zip64)에 있음
            hid, hs = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                v, k = extra[q + 4:q + 4 + hs], 0
                if usz == 0xFFFFFFFF:
                    usz, k = struct.unpack("<Q", v[k:k + 8])[0], k + 8
                if csz == 0xFFFFFFFF:
                    csz, k = struct.unpack("<Q", v[k:k + 8])[0], k + 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", v[k:k + 8])[0]
            q += 4 + hs
        out.append((name, method, csz, off))
        p += 46 + nl + el + cl
    return out


def select(entries):
    """계획의 규칙대로 파일을 고른다"""
    files = [e for e in entries if e[0].endswith(".c3d")]
    athletes = sorted({e[0].split("/")[0] for e in files})[:N_ATHLETES]
    picked = []
    for a in athletes:
        for tech in TECH:
            cand = sorted(e for e in files if e[0].startswith(a + "/") and f"-{tech}-E01-T01" in e[0])
            if cand:
                picked.append(cand[0])
    return picked


def fetch():
    (GT_DIR / "c3d").mkdir(parents=True, exist_ok=True)
    picked = select(zip_entries())
    for name, method, csz, off in picked:
        dst = GT_DIR / "c3d" / Path(name).name
        if dst.exists():
            continue
        head = http_range(off, off + 29)
        nl, el = struct.unpack("<HH", head[26:30])
        raw = http_range(off + 30 + nl + el, off + 30 + nl + el + csz - 1)
        data = zlib.decompress(raw, -15) if method == 8 else raw
        dst.write_bytes(data)
        print(f"{dst.name}  {len(data) / 1e6:.1f}MB")
    (GT_DIR / "files.json").write_text(json.dumps([p[0] for p in picked], indent=1))
    print(f"{len(picked)}개 파일 →", GT_DIR / "c3d")


# ------------------------------------------------------------------ C3D → 점
def load_c3d(path):
    """반환: 마커 이름 → (T,3) [m] (y 위로 바꿈, 빠진 프레임은 NaN), 초당 프레임 수"""
    import c3d
    with open(path, "rb") as f:
        r = c3d.Reader(f)
        labels = [str(s).strip().split(":")[-1] for s in r.point_labels]
        rate = float(r.point_rate)
        pts = np.stack([p for _, p, _ in r.read_frames()])     # (T, N, 5) = x, y, z, 잔차, 카메라 수
    xyz = pts[..., :3].astype(np.float64) / 1000.0             # Vicon은 mm, z가 위
    xyz[(pts[..., 3] < 0) | (np.abs(pts[..., :3]).sum(-1) == 0)] = np.nan
    out = {}
    for m in MARKERS:
        if m not in labels:
            return None, rate
        p = xyz[:, labels.index(m)]
        out[m] = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)     # (x, z, -y): y 위, 오른손 좌표계 유지
    return out, rate


def fill_nan(x):
    """마커가 빠진 프레임을 앞뒤 값으로 직선 보간 (양 끝은 가장 가까운 값)"""
    x = x.copy()
    t = np.arange(len(x))
    for c in range(x.shape[1]):
        ok = ~np.isnan(x[:, c])
        x[:, c] = np.interp(t, t[ok], x[ok, c])
    return x


def to_points(mk):
    """마커 → MediaPipe 번호 자리에 넣은 (T,33,3) 세계 좌표 (엉덩이·무릎·발목·뒤꿈치·발끝만 채움)와 몸이 보는 방향"""
    T = len(mk["LASI"])
    mid_asis, mid_psis = (mk["LASI"] + mk["RASI"]) / 2, (mk["LPSI"] + mk["RPSI"]) / 2
    left = mk["LASI"] - mk["RASI"]
    pw = np.linalg.norm(left, axis=1, keepdims=True)           # 골반 너비
    left /= pw
    fwd = mid_asis - mid_psis
    fwd -= (fwd * left).sum(1, keepdims=True) * left
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    up = np.cross(fwd, left)                                   # 앞 × 왼쪽 = 위 (y 위 오른손 좌표계에서)
    if np.median(up[:, 1]) < 0:
        up = -up
    P = np.zeros((T, 33, 3))
    base = mid_asis - 0.19 * pw * fwd - 0.30 * pw * up
    P[:, pp.L_HIP], P[:, pp.R_HIP] = base + 0.36 * pw * left, base - 0.36 * pw * left
    for idx, m in ((pp.L_KNEE, "LKNE"), (pp.R_KNEE, "RKNE"), (pp.L_ANKLE, "LANK"), (pp.R_ANKLE, "RANK"),
                   (29, "LHEE"), (30, "RHEE"), (31, "LTOE"), (32, "RTOE")):
        P[:, idx] = mk[m]
    f = np.median(fwd, axis=0)
    f[1] = 0
    return P, f / np.linalg.norm(f)


def camera_view(P, facing):
    """가상 카메라: 몸의 평균 위치에서 보는 방향으로 4m 앞, 높이 1.2m, 수평으로 몸을 봄.
    반환: 카메라 방향의 엉덩이 중심 3D (y 위), 화면 좌표 (T,33,2) [px]"""
    center = P[:, HIPS].mean((0, 1))
    cam = np.array([center[0], CAM_H, center[2]]) + CAM_DIST * facing
    look = -facing                                             # 카메라가 보는 방향 (수평)
    upv = np.array([0.0, 1.0, 0.0])
    right = np.cross(look, upv)                                # 화면 오른쪽
    rel = P - cam
    X, Y, Z = rel @ right, rel @ upv, rel @ look
    img = np.stack([W / 2 + FOCAL * X / Z, H / 2 - FOCAL * Y / Z], -1)
    seq = np.stack([X, Y, Z], -1)
    return seq - seq[:, HIPS].mean(1, keepdims=True), img


def my_height(seq, img, fps):
    """s22의 높이 복원과 같은 호출 (실제 영상 모드, 바닥선 3초 창)"""
    pp.CONTACT.update(window_s=3.0, fps=fps, tol=0.04)
    img_s = pp.smooth(pp.hampel(img, floor=2.0)[0], fps)
    contact, ground_px, _ = pp.detect_contact(img_s)
    out, _, _ = pp.height(seq, img_s, contact, fps, ground_px)
    return out[:, HIPS, 1].mean(1), contact


def evaluate(path, rng, height_fn=None):
    """height_fn(seq, img, fps, world) → (골반 높이, 닿음). None이면 지금의 높이 복원 (s26이 고친 규칙을 넣어 볼 때 씀)"""
    mk, rate = load_c3d(path)
    if mk is None:
        return dict(file=path.name, skipped="필요한 마커 이름이 없음")
    missing = float(np.mean([np.isnan(v).any(1).mean() for v in mk.values()]))
    if max(np.isnan(v).any(1).mean() for v in mk.values()) > 0.2:
        return dict(file=path.name, skipped=f"마커가 20% 넘게 빠짐 (평균 {missing:.0%})")
    step = max(1, int(round(rate / 30.0)))
    mk = {k: fill_nan(v)[::step] for k, v in mk.items()}
    fps = rate / step
    P, facing = to_points(mk)
    seq, img = camera_view(P, facing)
    gt_h = P[:, HIPS, 1].mean(1)
    low = P[:, pp.FOOT, 1].min(1)                              # 가장 낮은 발 마커의 높이
    air = low > np.percentile(low, 10) + 0.10                  # 정답에서 두 발이 다 뜬 프레임 (실험 C와 같은 10cm 기준)
    T = len(P)
    jumps = [(s, e) for s, e in runs_min(air, max(3, int(round(0.1 * fps)))) if s > 0 and e < T - 1]
    det = np.ones(T, bool)
    out = dict(file=path.name, tech=path.name.split("-")[4], athlete=path.name.split("-")[3], frames=T, fps=fps,
               missing=missing, gt_air_frames=int(air.sum()), n_jumps=len(jumps), gt_range_cm=float(np.ptp(gt_h) * 100),
               gt_lift=[lift(gt_h, s, e) for s, e in jumps])
    h_base = -seq[:, pp.FOOT, 1].min(1)
    out["base"] = height_metrics(h_base, gt_h, det, jumps)
    for name, im in (("K0", img), ("K1", img + rng.normal(0, NOISE_PX, img.shape))):
        h, contact = my_height(seq, im, fps) if height_fn is None else height_fn(seq, im, fps, P)
        out[name] = height_metrics(h, gt_h, det, jumps)
        out[name]["air_frames"] = int((~contact).sum())
        out[name]["false_air_frames"] = int((~contact & ~air).sum())
    return out


def summarize(rows):
    ok = [r for r in rows if "skipped" not in r]
    res = dict(n=len(ok), skipped=[r for r in rows if "skipped" in r], per_seq=ok, groups={})
    for g in ["all"] + list(TECH):
        sub = [r for r in ok if g == "all" or r["tech"] == g]
        if not sub:
            continue
        d = dict(n=len(sub), frames=int(sum(r["frames"] for r in sub)), gt_air_frames=int(sum(r["gt_air_frames"] for r in sub)),
                 gt_range_cm=float(np.mean([r["gt_range_cm"] for r in sub])))
        for k in ("base", "K0", "K1"):
            v = np.array([r[k]["height_rmse"] for r in sub])
            d[k] = dict(mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()))
        for k in ("K0", "K1"):
            diff = np.array([r[k]["height_rmse"] - r["base"]["height_rmse"] for r in sub])
            d[f"{k}_minus_base"] = dict(mean=float(diff.mean()), ci=bootstrap_ci(diff), n_lower=int((diff < 0).sum()))
            d[k]["false_air_frames"] = int(sum(r[k]["false_air_frames"] for r in sub))
            d[k]["seqs_with_false_air"] = int(sum(r[k]["false_air_frames"] > 0 for r in sub))
        diff = np.array([r["K1"]["height_rmse"] - r["K0"]["height_rmse"] for r in sub])
        d["K1_minus_K0"] = dict(mean=float(diff.mean()), ci=bootstrap_ci(diff), n_lower=int((diff < 0).sum()))
        res["groups"][g] = d
    return res


def write_md(res, path):
    L = ["# 발차기 정답으로 본 높이 복원 (s27_kick_gt_height.py)", "",
         f"Kyokushin 가라테 C3D {res['n']}개 (허공에 찬 조건, 선수 {len({r['athlete'] for r in res['per_seq']})}명). "
         "정답 마커를 가상 카메라로 투영해 높이 복원 단계만 잰 것이고, 영상에서 잰 값이 아니다.", "",
         "골반 높이 RMSE [cm] (시퀀스 중앙값을 뺀 뒤), 시퀀스 평균. 차이의 [ ]는 시퀀스 단위 부트스트랩 95% 구간.", "",
         "| 기술 | 개수 | 정답 골반 높이 범위 [cm] | 기준 (낮은 발을 바닥에) | K0 높이 복원 | K1 + 2D 잡음 5.8px | K0 − 기준 | K1 − 기준 | 잘못 '공중'으로 본 프레임 K0 / K1 (시퀀스 수) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for g, d in res["groups"].items():
        def diff(k):
            x = d[k]
            return f"{x['mean']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] ({x['n_lower']}/{d['n']} 낮아짐)"
        L.append(f"| {'전체' if g == 'all' else TECH[g]} | {d['n']} | {d['gt_range_cm']:.1f} | {d['base']['mean']:.2f} | {d['K0']['mean']:.2f} | "
                 f"{d['K1']['mean']:.2f} | {diff('K0_minus_base')} | {diff('K1_minus_base')} | "
                 f"{d['K0']['false_air_frames']} ({d['K0']['seqs_with_false_air']}) / {d['K1']['false_air_frames']} ({d['K1']['seqs_with_false_air']}) |")
    a = res["groups"]["all"]
    L += ["", f"- 전체 {a['frames']}프레임 중 정답에서 두 발이 모두 뜬 프레임은 {a['gt_air_frames']}개.",
          f"- 최댓값: 기준 {a['base']['max']:.2f}, K0 {a['K0']['max']:.2f}, K1 {a['K1']['max']:.2f}cm. "
          f"중앙값: 기준 {a['base']['median']:.2f}, K0 {a['K0']['median']:.2f}, K1 {a['K1']['median']:.2f}cm."]
    if res["skipped"]:
        L.append("- 뺀 파일: " + ", ".join(f"{r['file']} ({r['skipped']})" for r in res["skipped"]))
    L += ["", "## 시퀀스별", "", "| 파일 | 프레임 | fps | 정답 공중 프레임 | 기준 | K0 | K1 | K0 잘못 공중 | K1 잘못 공중 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["per_seq"]:
        L.append(f"| {r['file']} | {r['frames']} | {r['fps']:.0f} | {r['gt_air_frames']} | {r['base']['height_rmse']:.2f} | "
                 f"{r['K0']['height_rmse']:.2f} | {r['K1']['height_rmse']:.2f} | {r['K0']['false_air_frames']} | {r['K1']['false_air_frames']} |")
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        fetch()
        return
    files = sorted((GT_DIR / "c3d").glob("*.c3d"))
    if not files:
        raise SystemExit("C3D가 없음: 먼저 python s27_kick_gt_height.py --fetch")
    rng = np.random.default_rng(0)
    rows = []
    for f in files:
        r = evaluate(f, rng)
        rows.append(r)
        print(f.name, r.get("skipped") or f"기준 {r['base']['height_rmse']:.2f}  K0 {r['K0']['height_rmse']:.2f}  K1 {r['K1']['height_rmse']:.2f}cm")
    res = summarize(rows)
    out = RESULTS_DIR / "capture"
    (out / "kick_gt_height.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    write_md(res, out / "kick_gt_height.md")
    print("저장:", out / "kick_gt_height.md")


if __name__ == "__main__":
    main()
