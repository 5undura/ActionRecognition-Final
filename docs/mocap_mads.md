# MADS로 무술 동작의 캡처 정확도 재기

지금까지 캡처 정확도(MediaPipe, GVHMR, GEM-X, 높이 복원)는 AIST++ 춤 영상으로만 쟀다. 이 문서는 MADS(Martial Arts, Dancing and Sports) 데이터셋의 가라테·태극권 영상과 광학 모캡 정답으로 같은 지표를 처음 잰 기록이다. 계획은 결과를 보기 전에 적고 커밋했다.

## 0. 이용 조건

배포 페이지 http://visal.cs.cityu.edu.hk/research/mads/ 와 README.txt (http://visal.cs.cityu.edu.hk/static/downloads/MADS/README.txt)를 2026-12-05에 읽었다. 이용 조건에 해당하는 부분은 아래가 전부이고, 원문 그대로 옮겼다.

README.txt 머리말:

```
Copyright (c) 2017, City University of Hong Kong.
```

README.txt 의 인용 요구:

```
==== REFERENCES ====
If you use this dataset, please cite:

Weichen Zhang, Zhiguang Liu, Liuyang Zhou, Howard Leung, and Antoni B. Chan. "Martial Arts, Dancing and Sports Dataset: a Challenging Stereo and Multi-View Dataset for 3D Human Pose Estimation."  Image and Vision Computing, 61:22-39, May 2017.
```

README.txt 의 평가 관련 안내 (이용 조건은 아니지만 정답을 쓰는 방법이라 같이 옮겼다):

```
- If there is NaN in the ground-truth data, please consider it as an invalid frame, don't train use it and don't evaluate on it.
- For each action category, use leave-one-sequence out protocol to train the model, e.g. when test on Jazz-Jazz1 sequence, use all other Jazz sequences as the training data.
```

받은 zip 안의 MADS/COPYRIGHT.txt (전문):

```
MADS: Martial Arts, Dancing, and Sports Dataset

Copyright (c) 2017 Weichen ZHANG, Antoni CHAN
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither name of copyright holders nor the names of its contributors
may be used to endorse or promote products derived from this software
without specific prior written permission.


THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE REGENTS OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

배포 페이지에는 신청서나 재배포 금지 문구가 없고, 데이터는 공개 Google Drive 폴더 링크로 바로 받게 되어 있었다. COPYRIGHT.txt는 BSD 형식으로, 저작권 표시와 위 문구를 함께 두면 재배포를 허용한다. 그래서 신청 없이 진행했다. 영상과 원본 zip은 용량이 크고 저작권이 있어서 저장소에 올리지 않았고, 저장소에는 결과 숫자, 평가에 쓴 정답 부분집합(가라테·태극권 12시퀀스의 관절 좌표와 카메라 값, 작은 npz), 추정 결과만 넣었다. 정답 부분집합 폴더(data/mads_gt)에는 조건 2에 따라 COPYRIGHT.txt를 그대로 같이 넣었다. 인용은 위 논문으로 한다. 우리 실험은 학습을 하지 않고 이미 학습된 추정기를 평가만 하므로 leave-one-sequence-out 안내는 해당하지 않는다.

받은 것: Google Drive 폴더의 MADS_multiview.z01~z10과 MADS_multiview.zip (멀티뷰 영상과 정답). 깊이 영상(MADS_depth.*)은 받지 않았다.

## 1. 데이터 구조

받은 zip을 풀어 직접 확인했다. README와 다른 점이 몇 가지 있어서 실제 파일을 기준으로 적었다.

| 항목 | 확인한 내용 |
|---|---|
| 폴더 | MADS/multi_view_data/Kata (가라테), Taichi (태극권). 가라테 6시퀀스 F2 F3 F4 N2 N3 P3, 태극권 6시퀀스 S1~S6 |
| 영상 | 시퀀스마다 카메라 3대(C0 C1 C2) avi, MJPG 코덱, 512×384 (README의 1024×768을 반으로 줄인 것. 같이 들어 있는 mk_multiview_data.m이 bmp를 0.5배로 줄여 영상을 만든다) |
| 프레임 수 | 가라테 600, 태극권 800 (카메라 3대 모두 같음) |
| fps | 실제 촬영은 15fps(배포 페이지 "The multi-view data was captured at 15 fps"). 태극권 avi 머리 정보는 15, 가라테 avi는 30으로 적혀 있다. mk_multiview_data.m은 태극권·스포츠에만 FrameRate = 15를 넣었고, MATLAB VideoWriter의 기본값이 30이라 가라테 avi의 30은 기본값이 남은 것으로 보고 둘 다 15fps로 다뤘다 |
| 정답 | 시퀀스마다 <동작>_<시퀀스>_GT.mat, 변수 GTpose2 (셀 배열, 프레임마다 15×3, mm, 세계 좌표 y 위). README에는 19관절이라고 되어 있지만 실제 파일은 15관절이다. 관절 순서는 bodypose2pose.m (HumanEva 원통 몸 모델의 끝점) |
| 정답 빈 값 | NaN이 있는 프레임: 가라테 F3 1, N3 2, P3 92, 태극권 S3 10, S4 25, S5 33, S6 58. README대로 평가에서 뺀다 |
| 카메라 보정 | 동작마다 Calib_Cam0~2.mat (Bouguet 카메라 보정 툴박스 형식). KK(내부 행렬, 512×384 기준), kc(왜곡 k1 k2 p1 p2 k3), om_ext(회전 벡터), T_ext(이동, mm). X_cam = R(om_ext)·X + T_ext |
| 영상-정답 동기 | 모캡은 60Hz로 찍었지만 배포된 GT.mat은 이미 영상 프레임마다 하나씩(가라테 600, 태극권 800개)으로 맞춰져 있다. mk_multiview_data.m이 카메라 프레임 번호에 동작별 고정 오프셋(가라테 −119, 태극권 −260)을 더한 정답 프레임을 잘라 저장한다. 그래서 정답 k번째 = 영상 k번째 프레임이다 |

정답 관절과 s17 비교 관절의 대응. s17은 COCO 17관절 순서를 쓰고 오차는 몸 12관절(어깨·팔꿈치·손목·엉덩이·무릎·발목)로 잰다.

| s17 관절 (COCO 번호) | MADS 관절 (번호, bodypose2pose.m 이름) | 비교에 씀 |
|---|---|---|
| 왼어깨 (5) | 8 upperLArmProximal | 예 |
| 오른어깨 (6) | 11 upperRArmProximal | 예 |
| 왼팔꿈치 (7) | 9 upperLArmDistal | 예 |
| 오른팔꿈치 (8) | 12 upperRArmDistal | 예 |
| 왼손목 (9) | 10 lowerLArmDistal | 예 |
| 오른손목 (10) | 13 lowerRArmDistal | 예 |
| 왼엉덩이 (11) | 2 upperLLegProximal | 예 |
| 오른엉덩이 (12) | 5 upperRLegProximal | 예 |
| 왼무릎 (13) | 3 upperLLegDistal | 예 |
| 오른무릎 (14) | 6 upperRLegDistal | 예 |
| 왼발목 (15) | 4 lowerLLegDistal | 예 |
| 오른발목 (16) | 7 lowerRLegDistal | 예 |
| 코, 눈 2, 귀 2 (0~4) | 없음 | 아니오 |
| (대응 없음) | 0 torsoProximal(목), 1 torsoDistal(골반 가운데), 14 headDistal(머리 끝) | 아니오 |

뺀 관절과 이유: 얼굴 5점(코·눈·귀)은 MADS에 대응하는 점이 없다. 머리 끝(headDistal)은 정수리 쪽 원통 끝이라 코나 귀와 위치가 달라 대신 쓸 수 없다. 목과 골반 가운데는 COCO에 없는 점이라 뺐다. 몸 12관절은 모두 원통 몸 모델의 관절 끝점과 이름이 1:1로 맞아서 애매한 것이 없었다. 다만 정답이 마커 위치 그 자체가 아니라 원통 몸 모델을 마커에 맞춘 관절 중심이라, 엉덩이처럼 표면에서 먼 관절은 추정기의 관절 정의와 몇 cm 다를 수 있다. 이 차이는 모든 방법에 똑같이 들어가므로 방법끼리의 순서 비교에는 영향이 작지만, AIST++와 절대 크기를 비교할 때는 한계로 적는다.

변환은 `scripts/s50_mads_fetch.py`로 했다. 정답은 cm로 바꿔 COCO 17관절 순서(얼굴 5점은 NaN)로 data/mads_gt/<동작>_<시퀀스>.npz에 카메라 3대 값과 함께 저장했다(12개 합쳐 2.4MB).

## 2. 계획 (결과를 보기 전에 적고 커밋)

### 대상

- 가라테 6 + 태극권 6 = 12시퀀스, 전부. 프레임은 15fps 그대로 (가라테 600, 태극권 800).
- 주 카메라: 동작마다 정답의 왼·오른엉덩이로 몸 정면 방향을 구하고(s40_view_eval.azimuth와 같은 정의), 카메라 방향과의 수평 각도를 프레임마다 잰 뒤 시퀀스별 중앙값을 6시퀀스 평균해 가장 작은 카메라를 골랐다. 결과는 가라테 C0(47도, C1 106도, C2 101도), 태극권 C0(44도, C1 95도, C2 131도). 확인으로 정답을 화면에 투영했을 때 왼엉덩이가 오른엉덩이보다 화면 오른쪽에 있는 프레임 비율이 C0에서 가장 컸다(가라테 0.75, 태극권 0.85). 이 선택은 정답의 기하만 보고 했고 추정 결과는 보지 않았다 (data/mads_gt/main_camera.json).

### 방법 (5가지, 기존 스크립트 재사용)

| 이름 | 내용 | 쓰는 코드 |
|---|---|---|
| MediaPipe 원본 | s16의 extract(step 1)로 추출, 빈 프레임은 보간만 | s16_gt_fetch_aist.extract, motion_post.fill_gaps |
| MediaPipe + 후처리 | 후처리 전체(실제 영상 모드, 바닥선 3초 창) | s17_gt_eval.run_post |
| GVHMR | colab/gvhmr_batch.py 기본 설정(고정 카메라) | gvhmr_batch.py, s18의 smplx_to_mp33 |
| GEM-X | colab/gemx_batch.py --chunk-sec 50 (고정 카메라) | gemx_batch.py, s28의 soma_names_to_mp33 |
| GEM-X + 높이 복원 + 규칙 (c) | GEM-X 세계 좌표에 s22의 Ga2(GEM-X 관절을 화면에 투영한 2D로 높이 복원)와 s26의 공중 판정 규칙 (c) | s22의 world_to_cam_rot·to_npz_frame·set_pelvis_height, s26.height_with_rule(rule="c") |

- GVHMR·GEM-X 입력: 두 batch 스크립트는 영상을 30fps로 다시 쓰므로 15fps 영상을 그대로 넣으면 동작이 2배 빨라진다. 그래서 각 프레임을 두 번씩 쓴 30fps mp4(ffmpeg, libx264 crf 17)를 넣고, 결과는 짝수 프레임(원래 프레임 k = 출력 2k)만 쓴다. batch 스크립트는 고치지 않는다.
- 높이 복원과 규칙 (c)는 15fps로 다시 줄인 GEM-X 결과에 그대로 적용한다 (s26 height_with_rule에 fps=15).
- 자세 지표는 MediaPipe 원본·후처리는 s17처럼 MediaPipe world 좌표, GVHMR·GEM-X는 s17 --hmr처럼 카메라 좌표 관절을 쓴다. GEM-X + 높이 복원은 자세가 GEM-X와 같고 높이·발 미끄러짐만 달라진다.

### 지표 (s17, s22와 같은 정의)

- 정답을 주 카메라 좌표로 옮기고(X_cam = R·X + t), y를 뒤집고, 엉덩이 중심을 원점으로 한다. 몸 12관절.
- MPJPE, PA-MPJPE [mm], 무릎·엉덩이·팔꿈치 각도 오차 [도], 가속도 오차 [m/s²] (15fps 차분이라 AIST++ 30fps 값과는 절대 크기를 비교하지 않는다).
- 골반 높이 RMSE [cm] (s17 height_metrics, 시퀀스 중앙값을 뺀 뒤). MediaPipe 원본은 세계 높이가 없어서 높이는 후처리 값만 낸다(s29와 같음).
- 발 미끄러짐 [cm/s] (s22 foot_slide: 정답에서 발이 디뎌져 있는 프레임의 추정 발목 세계 수평 속도). 몸 전체 이동이 있는 세계 좌표를 내는 GVHMR, GEM-X, GEM-X + 높이 복원에만 낸다. MediaPipe는 엉덩이 중심 좌표라 몸 이동이 없어서 뺀다. s36의 결과 표와 같은 지표다.
- s17의 정답 신호(발목 속도, 골반 회전 속도, 공중 여부)와 s22의 정답 디딤 판정은 코드에 60fps가 박혀 있어서, 같은 식을 fps=15로 다시 계산한다 (s50_mads_eval 안에 같은 식으로 둔다). 구간(fast: 정답 발목 속도 상위 20%, rot: 골반 회전 속도 상위 20%)의 기준값은 MADS 12시퀀스의 평가 프레임에서 한 번 정한다.
- 평가 프레임: 정답이 NaN이 아니고, MediaPipe가 검출했고, 모든 추정기 결과가 있는 프레임 (모든 방법이 같은 프레임).
- 확인: 정답을 Bouguet 왜곡(k1 k2 p1 p2 k3)까지 넣어 화면에 투영한 점과 MediaPipe 2D의 거리 중앙값을 정답을 −3~+3프레임 밀면서 잰다. 0프레임에서 가장 작아야 동기와 보정이 맞는 것이다. 왼·오른쪽을 바꿔 붙인 정답과의 거리도 같이 재서 관절 대응의 좌우가 맞는지 본다.

### 가설과 판단 기준

모두 시퀀스 단위 짝 차이(s17의 paired: 부트스트랩 1만 번, 시드 0)의 95% 구간으로 판단한다. 12시퀀스 전체가 주 판단이고 가라테·태극권 각 6시퀀스는 참고로 낸다.

- H1 정확도 순서 GEM-X < GVHMR < MediaPipe가 무술에서도 같다: MPJPE에서 GEM-X − GVHMR의 상한 < 0 이고 GVHMR − MediaPipe 원본의 상한 < 0 이면 맞다. 둘 중 하나라도 아니면 아니다.
- H2 무술에서 GEM-X 오차가 AIST++ 62.6mm보다 크다: MADS 12시퀀스의 GEM-X MPJPE 시퀀스 평균의 부트스트랩 95% 구간 하한 > 62.6 이면 맞다. 데이터셋이 달라 짝 비교가 아니므로, 영상 해상도(512×384 대 1920×1080), 프레임 속도(15 대 30fps), 정답 종류(마커 모캡 + 몸 모델 대 9대 카메라 삼각측량), 관절 정의 차이가 같이 들어간 비교라고 적는다.
- H3 높이 복원이 골반 높이 오차를 줄인다: 골반 높이 RMSE에서 (GEM-X + 높이 복원 + 규칙 c) − GEM-X의 상한 < 0 이면 맞다.

부수로 MediaPipe 후처리 − 원본, 구간(fast, rot)별 MPJPE, 발 미끄러짐을 같은 방법으로 낸다.

### 결과에서 볼 것

- 방법별 표, 동작별(가라테/태극권) 표, AIST++ 결과(s17, s29, s36의 숫자)와 나란히 놓은 표.
- 가장 많이 틀린 장면: GEM-X(주 방법)의 프레임별 MPJPE가 가장 큰 프레임들을 시퀀스·프레임 번호(영상 프레임, 0부터)·가장 많이 틀린 관절로 적고, 그 프레임의 다른 방법 오차를 같이 적는다. 관절별 평균 오차도 동작별로 낸다.
- GPU 이름, 환경(파이썬·torch 버전), 방법별 처리 시간.

### 사후 (계획에 사후로 표시)

- 여러 시점 합치기 (s40_view_eval의 GEM-X 단순 평균 방식): 카메라 3대의 GEM-X 카메라 좌표 관절을 알려진 외부 파라미터로 세계 좌표에 옮기고(엉덩이 중심), 카메라끼리 평균한 뒤 주 카메라 좌표로 옮겨 같은 지표로 잰다. 조합은 C0 단독, C0+C1, C0+C2, 세 대 모두. 3대 평균 − C0 단독의 MPJPE 짝 차이를 낸다.

### 멈춤 규칙

- 주 카메라에서 정답 투영과 MediaPipe 2D 거리 중앙값이 0프레임에서 20px을 넘으면(512×384 영상) 동기나 보정을 잘못 읽은 것으로 보고 평가를 멈추고 원인부터 찾는다.
- 추정기가 실패한 시퀀스는 그 추정기가 들어간 짝 비교에서 빼고 수를 적는다.
