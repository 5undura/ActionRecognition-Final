# 발 미끄러짐 줄이기 2: 디딤 판정 개선과 골반 경로 최적화

최종 캡처 조합(GEM-X + 높이 복원 + 규칙 c + s36 F1)의 발 미끄러짐은 정답보다 훨씬 크다. AIST++ 처음 30시퀀스에서 정답 발목 16.8, F1 뒤 44.8 cm/s였고, MADS에서는 정답 3.3, GEM-X + 높이 복원 13.2 cm/s였다. 지난 실험(docs/mocap_extension.md의 Z, Z2, results/capture/foot_slide*.json)에서 원인은 두 가지로 나왔다. 첫째, 디딤 판정이 정답 디딤의 39%를 놓친다(재현율 0.61). 놓친 프레임에서는 GEM-X 세계 좌표의 발목이 평균 0.69 m/s로 움직이고 있어서 0.5 m/s 조건에 걸리지 않았다. 둘째, GEM-X 세계 좌표의 골반 이동 경로가 크게 흐른다(이동 범위 정답 71cm, GEM-X 162cm). 같은 GEM-X의 카메라 좌표 경로는 모양이 정답에 가깝지만(16cm) 깊이가 프레임마다 흔들려서, 그대로 쓰면 발 미끄러짐이 세 배가 됐다(Z2). 이번에는 이 두 가지를 고쳐 발 미끄러짐을 줄이면서 관절 위치 정확도는 유지하는 것이 목표다.

## 1. 조사 (결과를 보기 전에 적음, 2026-12-06)

GEM-X 출력에 발 접촉이나 정지 신뢰도 값이 있는지 확인했다.

- 저장된 출력: data/gemx_out의 npz 키는 joints_incam, joints_global, joint_names, K, src_frames, src_fps, step, n_src_frames, size, seconds, peak_vram_gb, filled_frames, world_to_yup, incam_/global_ body_pose, global_orient, transl, identity_coeffs, scale_params(조각으로 나눈 영상은 chunk_* 도)이다. 접촉이나 신뢰도 값은 없다.
- GEM-X 코드: 동작 네트워크(gem/motion/network/r3_matched.py)에 static_conf_head가 있고, 출력 이름은 static_conf_logits, 모양은 (배치, 프레임, 6)이다. 6개의 순서는 gem/motion/postprocess/api.py에 left_ankle, left_foot, right_ankle, right_foot, left_wrist, right_wrist로 적혀 있다. 대응하는 SOMA77 관절 번호는 gem/motion/postprocess/contact.py의 SOMA_CONTACT_JOINT_IDS = (69, 70, 74, 75, 14, 42)다. 값은 로짓이라 범위 제한이 없고, GEM-X 자신은 sigmoid로 0~1 확률로 바꿔 쓴다(correct_static_pose). correct_static_translation은 로짓이 양수인 관절이 하나라도 있는 프레임에서 softmax 가중 평균한 접촉 관절의 이동만큼 루트 이동을 빼는데, 우리 s36 F1과 같은 생각이다.
- GEM-X 기본 추론(gem/inference/body_video.py의 run_body_video)은 이 값을 결과에 담아 돌려주지만 접촉 보정(postprocess)은 하지 않는다. colab/gemx_batch.py는 관절과 SOMA 파라미터만 저장하고 static_conf_logits는 저장하지 않는다. 그래서 기존 출력에는 이 값이 없다.
- 결정: 본 비교의 C1은 3D 규칙 + MediaPipe 2D 단서만 쓴다. GEM-X 접촉 값은 AIST++ 60시퀀스만 GEM-X를 다시 돌려 얻고(아래 4의 사후), 사후 비교로 붙인다. MADS는 영상을 다시 받으려면 Google Drive 로그인이 필요해서 이번에는 하지 않는다.

## 2. 계획 (결과를 보기 전에 적고 커밋)

### 기준과 비교 대상

모두 s36의 base(GEM-X + 높이 복원 Ga2 + 규칙 c) 위에 하나씩 더한다. 관절끼리의 상대 위치와 관절 회전, 골반 높이는 어느 비교 대상도 바꾸지 않고, 몸 전체를 프레임마다 수평으로 옮기는 것만 다르다. 그래서 MPJPE, PA-MPJPE, 각도, 가속도 오차, 골반 높이 RMSE는 정의상 같아야 하고, 이 지표들은 구현 확인으로 본다.

- F1 (기준): s36의 world_contact(바닥 5cm 안, 발목 수평 속도 0.5 m/s 미만, 3프레임 이상)와 fix_trajectory를 그대로 import 해서 쓴다. MADS(15fps)에서도 코드를 바꾸지 않으므로 3프레임은 0.2초가 된다.
- C1 디딤 판정 개선 (scripts/s70_foot_contact.py): 발마다 다음이 모두 맞으면 디딤이다.
  - 높이: 뒤꿈치·발끝 중 낮은 점이 바닥(높이 복원 뒤 y=0)에서 h 안.
  - 움직임: 3D 발목 수평 속도 < v 이거나, 화면 2D 단서가 정지를 말할 것. 화면 2D 단서는 MediaPipe 2D 뒤꿈치·발끝의 화면 속도(5프레임 중앙값 필터 뒤, 둘 중 큰 값)를 몸 크기(그 시퀀스의 MediaPipe 2D 어깨 중심~엉덩이 중심 거리 중앙값, px)로 나눈 값이 k [몸/초] 미만이고, 그 발의 MediaPipe 가시도가 0.5 이상이고, 그 프레임이 고정 카메라 구간일 때만 쓴다.
  - 고정 카메라 구간: GEM-X 세계→카메라 회전(s22.world_to_cam_rot)이 시퀀스 평균 회전과 15도 안인 프레임. AIST++ 처음 4시퀀스에서 보니 카메라가 고정인데도 이 각도는 중앙값 3~4도, 최대 8~10도였다. 15도는 이것을 보고 정한 고정값이고 조정하지 않는다. 화면이 돌거나 움직이는 영상(발차기 유튜브 영상 일부)에서 2D 단서를 끄기 위한 것이다.
  - 길이: 위 조건이 0.1초 이상 이어진 구간만(30fps 3프레임, 15fps 2프레임).
  - 임계값 h, v, k는 AIST++ 처음 30시퀀스에서만, 정답 디딤(s22.gt_foot_contact) 대비 발·프레임 단위 F1 점수가 가장 큰 조합으로 정한다. 후보는 h ∈ {3, 5, 8, 12cm}, v ∈ {0.3, 0.5, 0.8, 1.2 m/s}, k ∈ {끔, 0.05, 0.1, 0.2, 0.3, 0.5}. k가 끔으로 뽑히면 C1은 3D 규칙의 숫자만 다시 고른 것이 되고, 그렇게 적는다. aist_new와 MADS에서는 고른 값을 고정해서 쓴다.
- C1F1: C1 판정으로 s36의 fix_trajectory를 한 것. 판정만 바꾼 효과를 본다.
- O1 경로 최적화 (주 변경, scripts/s70_traj_opt.py): 프레임마다 몸 전체의 수평 이동량 s_t (x, z 2개)를 변수로 두고 아래 세 항의 가중 최소제곱을 푼다. 판정은 C1을 쓴다.
  - (a) 디딤: 앞 프레임과 이 프레임에서 모두 디딘 발마다, 옮긴 뒤 발목의 세계 수평 이동이 0. (발목_t + s_t) − (발목_t−1 + s_t−1) = 0. 가중치 w_a.
  - (b) 화면: 골반(좌우 엉덩이 중심)과 두 발목을 옮긴 세계 좌표에서 고정 카메라 하나(회전 R0 = 프레임별 세계→카메라 회전의 평균에 가장 가까운 회전, 이동 T0 = 카메라 좌표 골반과 R0로 돌린 세계 골반의 차이의 시퀀스 평균)로 카메라 좌표로 옮기고, GEM-X의 K로 투영한 점이 MediaPipe 2D에 가깝게. 투영을 나누지 않은 식 X + (cx − u)·Z/fx = 0, Y + (cy − v)·Z/fy = 0 을 쓰면 s_t에 대해 선형이고, 값은 그 깊이에서 MediaPipe 2D 광선과의 옆 거리 [m]가 된다. MediaPipe와 GEM-X는 엉덩이·발목의 정의가 조금 달라서, 관절마다 시퀀스 전체의 (MediaPipe 2D − GEM-X 카메라 좌표 관절의 투영) 중앙값을 MediaPipe 2D에서 빼고 쓴다. MediaPipe가 검출했고 그 관절 가시도가 0.5 이상인 프레임만. 가중치 w_b.
  - (c) 매끄러움: 옮긴 골반 경로의 수평 가속도(이웃 세 프레임의 2차 차분)가 0. 가중치 w_c.
  - 여기에 s_t가 0(원래 경로)에서 멀어지지 않게 하는 아주 작은 항(가중치 1e-4)을 더해 풀이가 하나로 정해지게 한다. (구현 중 바꿈, 결과를 보기 전: 단위 테스트에서 이 항이 긴 시퀀스에서 누적된 이동을 끌어당겨 디딘 발이 2.9 cm/s 남는 것을 보고, 's의 시퀀스 평균 = 0'(가중치 1) 한 줄로 바꿨다. 몸 전체를 한꺼번에 옮기는 자유도만 막는다.)
  - 모든 항이 s에 대해 선형이라 scipy.sparse의 희소 행렬로 쌓고 scipy.sparse.linalg.lsqr로 푼다(GPU 쓰지 않음). 관절 회전과 자세는 그대로, 몸 전체를 s_t만큼 수평으로 옮긴다.
  - 가중치는 AIST++ 처음 30시퀀스에서만 정한다. w_a = 1로 두고 w_b ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}, w_c ∈ {1, 10, 100, 1000} 격자에서, 이동 경로 RMSE의 시퀀스 평균이 F1보다 크지 않은 조합 중 발 미끄러짐의 시퀀스 평균이 가장 작은 것을 고른다. 이 조건을 만족하는 조합이 없으면 이동 경로 RMSE가 가장 작은 조합을 쓰고 그렇게 적는다. 가중치는 각 항의 제곱 잔차에 곱한다. (a)는 프레임 사이 이동 [m], (b)는 위치 [m], (c)는 프레임 단위 2차 차분 [m]이라 크기가 서로 달라서 후보 범위를 넓게 잡았다.

### 지표

s36과 같은 것: 발 미끄러짐 [cm/s] (s22.foot_slide, 정답 디딤 프레임의 추정 발목 세계 수평 속도), MPJPE, PA-MPJPE [mm], 가속도 오차 [m/s²], 골반 높이 RMSE [cm], 이동 경로 RMSE [cm] (s36.rigid2d_rmse), 디딤 판정의 정밀도·재현율·F1 점수(정답 디딤 대비, 발·프레임 단위, MediaPipe 검출 프레임). 여기에 바닥 뚫림 깊이를 더한다: 프레임마다 뒤꿈치·발끝 4점 중 가장 낮은 점의 높이가 0보다 아래면 그 깊이 [cm]의 평균(평가 프레임 전체)과 1cm 넘게 뚫린 프레임 비율. 이번 비교 대상은 모두 높이를 바꾸지 않으므로 바닥 뚫림은 모두 같게 나와야 하고, 기록과 발차기 사후 비교용으로 적는다.

MADS는 s50_mads_eval.py의 읽기 함수(load_hmr, fill_frames, interp_nan, gt_foot_contact)와 같은 프레임 고르기(정답 NaN 아님, MediaPipe 검출, GEM-X 결과 있음)를 import 해서 쓴다. MADS 정답 디딤은 s50.gt_foot_contact(fps=15)다. 지표 식은 s20.measure, s17.height_metrics, s22.foot_slide로 s50과 같다.

### 가설과 판단 기준

- 주 판단: O1 − F1의 시퀀스 단위 짝 차이(s17.paired, 부트스트랩 1만 번, 시드 0)에서 발 미끄러짐 95% 구간의 상한 < 0 이고, MPJPE 95% 구간의 상한 ≤ +1mm 이면 그 세트에서 통과다. 확인 세트는 AIST++ 새 30시퀀스(aist_new)와 MADS 12시퀀스(카메라 C0) 두 개이고, 두 세트에서 모두 통과해야 O1을 채택한다.
- 함께 적는 것: C1 − F1, C1F1 − F1의 같은 짝 차이, 이동 경로 RMSE의 차이, 디딤 판정의 정밀도·재현율·F1 점수(F1의 판정과 C1의 판정).
- AIST++ 처음 30시퀀스는 값을 정하는 데 썼으므로 결과를 참고로만 적는다.
- 예상: C1은 재현율을 0.61에서 0.75 이상으로 올린다. C1F1은 F1보다 발 미끄러짐을 조금 더 줄인다. O1은 화면 항 덕분에 경로가 덜 흐르고 디딘 발이 붙어서, 발 미끄러짐을 AIST++에서 30 cm/s 아래로 낮춘다. MPJPE는 정의상 같다.
- 걱정: (b)는 카메라가 고정이라는 가정에 기대고, GEM-X의 세계→카메라 회전 자체가 프레임마다 몇 도씩 흔들린다. MediaPipe 2D의 발목이 틀린 프레임(가려짐, 좌우 바뀜)에서는 경로를 잘못 끌 수 있다. 디딤 항이 강하면 F1처럼 잘못 잡은 디딤에서 몸을 끌고 간다.

### 사후 (계획에 사후로 표시)

- GEM-X 접촉 값 (사후 C2, C2O1): scripts/s70_gemx_contact.py가 colab/gemx_batch.py와 같은 영상 다시 쓰기(그 파일의 rewrite_video를 import, 파일은 고치지 않음)로 GEM-X를 다시 돌려 static_conf_logits만 원래 영상 프레임 번호와 함께 data/gemx_contact/aist, data/gemx_contact/aist_new에 저장한다. AIST++ 영상은 s16의 download(로그인 필요 없음)로 저장소 밖 임시 폴더에 다시 받는다. 먼저 3시퀀스에서 다시 돌린 관절이 기존 data/gemx_out과 같은지(관절 거리) 확인한다. 거의 0이 아니면 원인을 적고 C2는 참고로만 쓴다.
  - C2: 발마다 sigmoid(발목 로짓)와 sigmoid(발 로짓) 중 큰 값 > p 이면 디딤(0.1초 이상 이어진 구간). p는 AIST++ 처음 30에서 정답 디딤 대비 F1 점수가 가장 큰 값을 0.05~0.95(0.05 간격)에서 고른다.
  - C2O1: C2 판정으로 O1(가중치는 위에서 정한 것 그대로).
  - 판단은 aist_new 30에서 C2O1 − F1, C2O1 − O1을 같은 방법으로 낸다. MADS는 접촉 값이 없어서 C2 칸을 비운다.
  - 저장 함수(save_contact)는 s70_gemx_contact.py 안에 따로 두어, 앞으로 다른 스크립트(예: 새 GEM-X 배치 스크립트)가 import 해서 GEM-X 결과와 함께 접촉 값을 저장할 수 있게 한다.
- 발차기 31개 영상(data/gemx_out의 train, test, test2): 가장 좋은 설정을 적용해 정답 없이 볼 수 있는 값(디딤으로 본 프레임의 발목 수평 속도, 바닥 뚫림, 골반 경로 범위)을 base, F1과 비교한다.
- BVH 예시 2개(AIST++ 1, 발차기 1)를 s35_export_bvh_gemx.py와 같은 방식으로 results/bvh/foot_slide2/에 만들고, s35의 FK 왕복 오차 확인도 같이 한다.

### 멈춤 규칙

- base와 F1의 발 미끄러짐이 s36의 결과(처음 30: 53.8, 44.8 / aist_new: 50.3, 39.8 cm/s)와 0.1 cm/s 넘게 다르면 평가 코드를 잘못 짠 것으로 보고 멈춘다.
- MADS의 GEM-X + 높이 복원 발 미끄러짐이 s50의 13.2 cm/s와 0.1 넘게 다르면 멈춘다.
- MPJPE가 base와 0.01mm 넘게 다른 비교 대상이 있으면 몸을 수평으로만 옮긴다는 구현이 틀린 것이므로 멈춘다.

### 파일

- scripts/s70_foot_contact.py (판정), scripts/s70_traj_opt.py (경로 최적화), scripts/s70_gemx_contact.py (사후, GEM-X 접촉 값), scripts/s71_foot_slide2_eval.py (평가, 결과 보기 전에 커밋), tests/test_foot_contact.py (가짜 궤적에서 정지 구간 검출, 미끄러진 발이 최적화 뒤 멈추는지)
- 결과: results/capture/foot_slide2.md, .json, results/figures/capture_foot_slide2.png
- 새 코드는 MIT로 공개할 것이라 GVHMR·SMPL·GEM-X 코드를 복사하지 않고, 이 저장소의 함수를 import 하거나 새로 짠다.
