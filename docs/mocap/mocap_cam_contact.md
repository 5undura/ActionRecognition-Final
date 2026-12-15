# 움직이는 카메라에서 디딤 판정(C1) 고치기

> 12/9 이전의 기록이다. 여기 나오는 발차기 영상 수(31·34개 등)와 분류기 숫자는 태권도 영상만으로 데이터셋을 바꾸기 전 것이다. 새 데이터(32영상) 숫자는 `docs/report_draft.md`에 있다. AIST++·MADS처럼 정답이 있는 데이터의 숫자는 데이터셋 변경과 관계없다.

이 문서의 1~5절은 결과를 보기 전에 적고 커밋했다. 계획을 바꿀 일이 생기면 바꾸기 전에 6절에 이유와 바뀐 내용을 먼저 적는다. 결과를 본 뒤 더한 것은 "사후"로 표시하고 판정에 쓰지 않는다.

## 1. 배경과 가설

results/capture/mocap_camera.md 에서 GEM-X 기본(static) 결과를 지금 후처리(규칙 ce, C1, F1)에 넣었을 때 접촉 재현율이 고정 카메라 0.842, 팬 0.698, 줌 0.801 이었다. C1(scripts/s70_foot_contact.py 의 contact_c1)은 발 높이가 낮고, 3D 발목 수평 속도가 느리거나 MediaPipe 2D 발 속도(foot_speed_2d)가 느리면 디딤으로 본다. 2D 단서는 고정 카메라 구간(static_frames)에서만 쓴다. 그런데 static_frames 는 GEM-X 세계→카메라 회전으로 재기 때문에 화면이 움직여도 거의 모든 프레임을 고정으로 본다(report.json 의 static_camera_ratio 가 늘 1.00 근처).

가설은 두 가지다.
- H1: 카메라가 움직이면 땅에 붙은 발도 화면에서 움직여 2D 단서가 디딤을 놓친다. 앞 프레임과 이 프레임 사이의 배경 변환으로 카메라 움직임을 빼면(M2) 2D 단서가 다시 살아나 재현율이 오르고, F1 이 더 많은 디딤을 고정해 발 미끄러짐이 준다.
- H2: 고정 카메라 판정을 배경 움직임으로 바꾸면(M1) 화면이 따라가며 움직일 때 2D 단서가 틀린 디딤을 만드는 일이 준다. 이것만으로는 재현율이 오르지 않을 수 있다(2D 단서를 끄는 쪽이라서).

GEM-X background 모드는 쓰지 않는다. 이 작업은 GEM-X 기본(static) 결과 위의 후처리만 다룬다.

## 2. 방법

### 2.1 배경 움직임 재기 (scripts/s83_bg_motion.py, MIT 로 새로 작성)

GEM-X 와 같은 프레임(사람 상자 npz 의 src_frames, 다시 쓴 30fps 영상의 원본 프레임 번호)마다 앞 프레임과의 배경 변환을 구한다.
- 영상을 cv2 로 처음부터 읽어 src_frames 에 든 프레임만 쓴다. 가로 640px 흑백으로 줄여 계산하고, 구한 호모그래피는 원래 화소 좌표로 되돌린다(H = S⁻¹ H_small S, S = diag(s, s, 1)).
- 배경 가리개: 사람 상자(s60 이 고른 상자, 가운데 기준 가로세로 1.3배로 키움) 밖. 앞 프레임과 이 프레임의 상자를 둘 다 뺀다. --no-select 로 상자가 없으면 MediaPipe 33관절의 최소·최대 좌표 상자(검출 안 된 프레임은 앞뒤로 보간)를 쓴다.
- 기본 방법: SIFT 특징점(최대 1500개, 가리개 안) → 거리 비율 0.75 검사 → RANSAC 호모그래피(재투영 문턱 3px, 줄인 화면 기준). 인라이어가 20개 이상이면 쓴다.
- 대신하는 방법: 특징점이 모자라거나 호모그래피를 못 구하면, s82_camera_flow 와 같은 Farneback 광류(가로 320px 흑백, 같은 파라미터)를 구하고 배경 화소 광류의 x, y 중앙값을 평행 이동 하나로 쓴다(H = 평행 이동 행렬).
- 둘 다 안 되면(배경 화소가 화면의 10% 미만) bg_ok = False, H = 단위 행렬로 둔다.
- 저장(work/bg/<이름>.npz 또는 --out 폴더): bg_H (T,3,3) 앞 프레임 → 이 프레임(첫 프레임은 단위 행렬), bg_shift_pct (T,), bg_ok (T,), bg_method (T,) 0 실패, 1 SIFT, 2 Farneback, src_frames, size(가로, 세로), fps.
- bg_shift_pct: 화면 가로·세로의 0.25, 0.5, 0.75 지점 9개를 H 로 옮긴 거리의 평균을 화면 가로 대비 %로 바꾸고 fps 를 곱한 값 [%/초]. 줌도 잡으려고 가운데 한 점이 아니라 9점을 쓴다. 첫 프레임은 둘째 프레임 값을 쓴다. bg_ok 가 False 인 프레임은 NaN.

### 2.2 쓰는 방법 (변형)

C1 의 h 0.12, v 0.5, k 0.5 는 바꾸지 않는다(foot_slide2_tune.json). 새 함수는 s70_foot_contact.py 에 더하고 contact_c1, foot_speed_2d, static_frames 의 기본 동작은 바꾸지 않는다.
- M0: 지금 그대로. 고정 판정 static_frames, 2D 속도 foot_speed_2d.
- M1: 고정 판정만 바꾼다. bg_shift_pct 에 5프레임 중앙값 필터를 거친 값이 문턱 T1 미만인 프레임만 고정으로 보고 그때만 2D 단서를 쓴다. bg_ok 가 False 인 프레임은 M0 의 static_frames 값을 그대로 쓴다.
- M2: 2D 발 속도에서 카메라 움직임을 뺀다. 발 위치는 M0 와 같이 빈 프레임 보간 → 5프레임 중앙값 필터를 거친다. 속도는 M0 의 np.gradient(가운데 차분)와 같은 꼴로, 이웃 프레임 발 위치를 이 프레임 화면으로 옮긴 뒤 잰다.
  v_t = (H_{t+1}⁻¹ p_{t+1} − H_t p_{t−1}) / 2,  첫 프레임 v_0 = H_1⁻¹ p_1 − p_0,  끝 프레임 v_{T−1} = p_{T−1} − H_{T−1} p_{T−2}
  (H_t 는 t−1 → t 배경 변환, p 는 동차 좌표로 옮긴 뒤 다시 나눈다). 모든 H 가 단위 행렬이면 M0 와 똑같다. 그 뒤 뒤꿈치·발끝 중 큰 값, 몸 크기로 나누기, 가시도·검출 조건은 M0 와 같다. bg_ok 가 False 인 프레임의 H 는 단위 행렬(=M0)이다. 고정 판정은 M0(static_frames) 그대로.
- M3: M2 의 속도 + M1 의 고정 판정(문턱 T3, M1 과 따로 조정).

### 2.3 연결

- s70_foot_contact.py: foot_speed_2d_comp(img, vis, det, fps, H), static_from_bg(shift, ok, fallback, thr), contact_c1 에 v2d(미리 잰 2D 속도)를 받는 선택 인자를 더한다. 인자를 안 주면 지금과 같다.
- mocap/postprocess.py: solve(..., bg=None, cam_contact="m0") 와 process(..., bg_npz=None, cam_contact=...). bg 파일이 없으면 M1~M3 를 쓸 수 없고 M0 로 돈다(경고를 report 에 적는다). bg 파일이 있으면 report.json 에 static_camera_ratio_bg(T1 기준 새 고정 판정 비율)와 bg_shift_pct_median 을 적는다. bg 는 GEM-X src_frames 로 맞춘다.
- mocap/run.py: post 앞에 bg 단계를 더한다(work/bg/<이름>.npz, GPU 필요 없음). 사람 상자를 쓰고 --no-select 면 MediaPipe 몸 상자를 쓴다. --cam-contact m0|m1|m2|m3 옵션을 둔다. 기본은 판정 결과로 정한다(4절).

## 3. 세트

- 조정 세트: AIST++ 처음 30(data/gemx_out/aist 와 같은 시퀀스, 정답 data/aist_gt)의 팬·줌 영상. s80_virtual_pan.py 를 지난번과 같은 시드([시퀀스 번호, 종류], 팬 0 줌 1)로 만든다. 지난번 결과의 crop_inside 와 같은지 보고 같은 영상인지 확인한다.
- 판정 세트: AIST++ 새 30(data/gemx_out/aist_new, 정답 data/aist_gt_new)의 고정(원본)·팬·줌. 팬·줌은 s80 으로 새로 만들고 시드는 [100 + 시퀀스 번호, 종류] 로 한다(조정 세트 시드 0~29 와 겹치지 않음).
- 영상 처리 조건 (두 세트 같음)
  - 팬·줌 영상의 GEM-X 는 기본 static 으로 run.py 와 같은 옵션(--chunk-sec 50 --align-chunks --shared-shape S2)과 s60 상자(--boxes-from)로 돌린다. 고정 원본은 기존 data/gemx_out/aist_new 를 쓴다.
  - 사람 상자는 s60(--rule mp --stitch, YOLOX COCO, run.py 와 같음)으로 만들고 정답 투영 상자는 쓰지 않는다. MediaPipe 는 s60 --mp aist 와 같은 data/aist_keypoints*/fps30 파일을 쓴다. aist_new 는 폴더가 달라 --mp dir 로 같은 파일을 넘긴다. 팬·줌 영상의 MediaPipe 는 지난번과 같이 원본 MediaPipe 를 창 좌표로 옮긴 것(u' = (u − x0)·1280/w)이다. s60 과 후처리 둘 다 이것을 쓴다. 잘라 만든 영상에 MediaPipe 를 다시 돌리지 않는 것은 카메라 움직임만 바뀌게 하려는 것이다.
  - 배경 움직임은 각 영상(원본 또는 잘라 만든 영상)과 그 영상의 s60 상자로 s83 이 잰다.
- 빼는 시퀀스는 s81 과 같은 규칙(MediaPipe 키포인트 없음, 검출 30프레임 미만)이다.

## 4. 지표, 문턱 고르기, 기준

지표는 s81_camera_eval.evaluate 와 같은 정의로 잰다(solve 에 bg 와 변형만 넘기는 옵션을 더하고, 새 30 은 키포인트·정답 폴더만 바꾼다).
- 접촉 정밀도·재현율·F1: s70.counts 를 시퀀스마다 세고, 표에는 모두 더한 값, 짝 비교에는 시퀀스마다 계산한 값.
- 발 미끄러짐 foot_slide (solve 뒤, 정답 디딤 프레임의 발목 수평 속도) [cm/s], 골반 경로 오차 traj_rmse [cm], 골반 높이 RMSE [cm], MPJPE [mm], 고정 판정 비율(M0 는 static_frames, M1·M3 는 새 판정).

문턱 고르기 (조정 세트만)
- 후보: T ∈ {0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30} %/초.
- 규칙: 조정 세트 팬·줌 전체(두 종류 시퀀스를 모두 합침)의 접촉 F1(개수를 모두 더해 계산) 최대. 차이가 0.001 미만이면 큰 문턱(2D 단서를 더 많이 쓰는 쪽)을 고른다. M1 과 M3 를 따로 고른다. M0, M2 는 조정할 것이 없다.

판정 기준 (판정 세트, 변형 − M0, 시퀀스 단위 짝 부트스트랩 95% 구간, s17.paired, 1만 번, 시드 0)
- 팬과 줌 각각: 접촉 재현율 구간 하한 > 0, 발 미끄러짐 구간 상한 < 0.
- 고정 원본: 접촉 F1 구간 하한 ≥ −0.01, 발 미끄러짐 구간 상한 ≤ +0.5cm/s, 골반 높이 구간 상한 ≤ +0.2cm.
- 세 조건을 모두 넘은 변형이 통과다. 여럿이면 판정 세트 팬·줌 발 미끄러짐 평균(두 종류 평균의 평균)이 가장 낮은 것을 고른다. 통과한 변형이 있으면 mocap/postprocess.py 와 run.py 의 기본으로 넣는다. 없으면 옵션으로만 두고 이유를 적는다.

참고 (판정에 안 씀)
- MADS 12(고정 카메라, data/gemx_out/mads, 정답 data/mads_gt): 고른 변형(없으면 가장 나은 변형)이 M0 보다 나빠지지 않는지. MADS 영상은 s50_mads_fetch 로 저장소 밖에 받고, 사람 상자 대신 MediaPipe 몸 상자로 배경 움직임을 잰다.
- 발차기 31개(data/gemx_out 의 train·test·test2, 상자 data/gemx_boxes/sel): 새 고정 판정 비율과 디딤 비율이 M0 와 어떻게 다른지. 기존 발차기 npz 에는 관절 회전이 없어 BVH 는 못 쓰니 solve 까지만 한다. 유튜브가 막는 영상은 빼고 그 사실을 적는다.

## 5. 결과 파일

- scripts/s83_bg_motion.py (배경 움직임), scripts/s84_cam_contact_eval.py (조정·판정·참고)
- results/capture/mocap_cam_contact.md, mocap_cam_contact.json, results/figures/mocap_cam_contact.png
- 영상, 잘라 만든 영상, 새 GEM-X npz, 배경 npz 는 저장소 밖(C:/3DMoCap/cam_work)에 두고 끝나면 지운다.

## 6. 계획 변경

(아직 없음)

## 7. 결과와 판정

자세한 표는 results/capture/mocap_cam_contact.md 에 있다. 문턱은 조정 세트에서 M1, M3 모두 후보 중 가장 큰 30%/초가 골라졌다.

판정 세트(AIST++ 새 30, 변형 − M0, 95% 구간)
- M2 팬: 재현율 +0.114 [+0.086, +0.144], 발 미끄러짐 −8.04 [−10.73, −5.65] cm/s
- M2 줌: 재현율 +0.059 [+0.040, +0.080], 발 미끄러짐 −4.46 [−6.35, −2.74] cm/s
- M2 고정: F1 −0.002 [−0.006, +0.002], 발 미끄러짐 +0.53 [+0.10, +1.06] cm/s, 골반 높이 0
- M3 은 M2 와 거의 같았고 고정 발 미끄러짐이 +0.50 [+0.07, +1.04] cm/s 였다.
- M1 은 문턱 30%/초에서 거의 모든 프레임을 고정으로 보아 M0 와 같았다(팬·줌 재현율 차이 하한 0).

통과한 변형은 없다. M2, M3 는 팬·줌 조건을 모두 넘었지만 고정 발 미끄러짐 상한(+1.06, +1.04)이 기준 +0.5 를 넘었다. M1 은 팬·줌 조건을 넘지 못했다. 그래서 기본은 m0 로 두고 M1~M3 는 postprocess.process(cam_contact=...)와 run.py --cam-contact 옵션으로만 둔다. 카메라가 움직이는 영상이라는 것을 아는 경우에는 --cam-contact m2 가 판정 세트 팬·줌에서 발 미끄러짐을 줄였다. 고정 카메라에서 나빠지는 이유는 고정 카메라에서도 SIFT 호모그래피가 정확한 단위 행렬이 아니라 그 잡음(시퀀스 중앙값 0.31%/초)이 2D 발 속도에 더해지기 때문으로 본다.
