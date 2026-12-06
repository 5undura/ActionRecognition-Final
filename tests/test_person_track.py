"""scripts/s60_person_track.py 의 고르기·잇기·채우기 시험 (가짜 트랙, GPU 필요 없음)

사용: python tests/test_person_track.py   (pytest가 있으면 python -m pytest tests 로도 된다)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import s60_person_track as pt  # noqa: E402

T = 20


def person_at(cx, cy=200.0, h=200.0):
    """중심 (cx, cy), 키 h인 사람의 MediaPipe 33관절 화면 좌표 (몸 12관절만 의미 있게)"""
    p = np.zeros((33, 2))
    for j in range(33):
        p[j] = (cx, cy)
    for j in (11, 12, 13, 14, 15, 16):                       # 상체: 위쪽 절반
        p[j] = (cx + (j % 2 - 0.5) * 30, cy - h * 0.3)
    for j in (23, 24, 25, 26, 27, 28):                       # 하체: 아래쪽 절반
        p[j] = (cx + (j % 2 - 0.5) * 30, cy + h * 0.3)
    return p


def box_at(cx, cy=200.0, h=200.0, w=80.0):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def per_frame_from(tracks):
    """{tid: {frame: box}} → per_frame [(box, tid, score)]"""
    pf = [[] for _ in range(T)]
    for tid, fb in tracks.items():
        for f, b in fb.items():
            pf[f].append((b, tid, 0.9))
    return pf


def test_overlap_scores():
    mp = np.stack([person_at(100), person_at(100), np.zeros((33, 2))])
    s = pt.overlap_scores(np.stack([box_at(100), box_at(400), box_at(100)]), mp)
    assert np.allclose(s, [1.0, 0.0, 0.0])                   # 안 / 밖 / MediaPipe 없음


def test_select_prefers_mediapipe_person_over_larger_track():
    # 트랙 1: 크고 오래 나오지만 MediaPipe가 잡은 사람이 아님. 트랙 2: MediaPipe 사람
    tr = {1: {f: box_at(500, h=300, w=150) for f in range(T)}, 2: {f: box_at(100) for f in range(T)}}
    tracks = pt.build_tracks(per_frame_from(tr))
    mp = np.stack([person_at(100) for _ in range(T)])
    assert pt.area_track(tracks) == 1
    assert pt.select_track(tracks, mp, "mp") == 2
    assert pt.select_track(tracks, mp, "area") == 1


def test_stitch_fills_gap_with_non_overlapping_track():
    # 같은 사람이 0~9 프레임은 트랙 2, 12~19는 트랙 5 (추적이 끊김). 트랙 7은 다른 사람 (계속 나옴)
    tr = {2: {f: box_at(100 + f) for f in range(10)}, 5: {f: box_at(100 + f) for f in range(12, T)},
          7: {f: box_at(500) for f in range(T)}}
    tracks = pt.build_tracks(per_frame_from(tr))
    mp = np.stack([person_at(100 + f) for f in range(T)])
    sel = pt.select_track(tracks, mp, "mp")
    assert sel == 2
    boxes, src, tid, log = pt.assemble(tracks, sel, T, mp, stitch=True)
    assert (tid[12:] == 5).all() and (src[12:] == 2).all()   # 트랙 5로 이음
    assert (src[10:12] == 0).all()                           # 아무 트랙도 없는 10~11은 보간으로 남음
    assert 7 not in tid                                      # 고른 트랙과 같이 나온 트랙 7은 후보가 아님
    filled = pt.fill_boxes(boxes)
    assert np.allclose(filled[10], box_at(110)) and np.allclose(filled[11], box_at(111))   # 9와 12 사이 직선 보간


def test_stitch_rejects_low_overlap_candidate():
    # 빈 구간에 나오는 후보가 MediaPipe 사람과 멀리 있으면 (겹침 비율 < 0.5) 쓰지 않는다
    tr = {2: {f: box_at(100) for f in range(10)}, 9: {f: box_at(600) for f in range(10, T)}}
    tracks = pt.build_tracks(per_frame_from(tr))
    mp = np.stack([person_at(100) for _ in range(T)])
    boxes, src, tid, log = pt.assemble(tracks, 2, T, mp, stitch=True)
    assert (src[10:] == 0).all() and log["rejected"] and not log["stitched"]
    filled = pt.fill_boxes(boxes, 1000, 1000)
    assert np.allclose(filled[15], box_at(100))              # 뒤쪽은 마지막 상자로 채움


def test_stitch_off_keeps_selected_only():
    tr = {2: {f: box_at(100) for f in range(10)}, 5: {f: box_at(100) for f in range(12, T)}}
    tracks = pt.build_tracks(per_frame_from(tr))
    mp = np.stack([person_at(100) for _ in range(T)])
    _, src, _, _ = pt.assemble(tracks, 2, T, mp, stitch=False)
    assert (src[:10] == 1).all() and (src[10:] == 0).all()


def test_leading_gap_and_clamp():
    b = np.full((5, 4), np.nan)
    b[2] = [-10, -10, 50, 50]
    b[4] = [10, 10, 2000, 60]
    f = pt.fill_boxes(b, 640, 480)
    assert np.allclose(f[0], [0, 0, 50, 50]) and np.allclose(f[4], [10, 10, 639, 60])


def test_gaps_of():
    assert pt.gaps_of(np.array([0, 1, 1, 0, 0, 1, 0], bool)) == [(0, 0), (3, 4), (6, 6)]


def test_prefetch_same_as_plain():
    # --prefetch 는 읽기·전처리를 다른 스레드에서 할 뿐, 검출·추적 결과는 prefetch 0과 같아야 한다 (GEM-X의 ByteTracker가 필요, gemx_env)
    try:
        import gem.common.detectors.bytetrack  # noqa: F401
    except ImportError:
        print("  (gem 없음, 건너뜀)")
        return

    class Sess:                                  # 입력 화소 평균으로 상자 하나를 만드는 가짜 ONNX 세션
        def get_inputs(self):
            return [type("I", (), {"name": "images"})()]

        def run(self, _, feed):
            m = float(feed["images"].mean())
            return [np.array([[m, 50.0, m + 40.0, 150.0, 0.9]], np.float32)]

    class Det:
        sess = Sess()

        def _preprocess(self, img):
            return img.astype(np.float32), 1.0

        def _postprocess(self, out, ratio):
            return out[:, :4] / ratio, out[:, 4]

        def detect(self, img):
            p, r = self._preprocess(img)
            return self._postprocess(self.sess.run(None, {"images": p.transpose(2, 0, 1)[None]})[0], r)

    frames = [np.full((32, 32, 3), 10 + 3 * i, np.uint8) for i in range(T)]
    a, b = pt.detect_track_all(frames, Det(), 0), pt.detect_track_all(frames, Det(), 3)
    assert len(a) == len(b) == T
    for x, y in zip(a, b):
        assert [t for _, t, _ in x] == [t for _, t, _ in y]
        assert all(np.allclose(bx, by) for (bx, _, _), (by, _, _) in zip(x, y))


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok {name}")
    print(f"{n}개 통과")
