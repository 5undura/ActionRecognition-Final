# 라이선스와 외부 자료

이 저장소에서 내가 쓴 코드(`scripts/`, `mocap/`, `tests/`, `colab/`, `docs/`)는 MIT 라이선스다 (`LICENSE`). 아래는 그 밖의 부분과, 실행할 때 쓰는 외부 소프트웨어·모델·데이터의 조건이다. 외부 모델 가중치, 몸 모델 파일, 원본 영상은 저장소에 넣지 않았고 쓰는 사람이 각자 받는다. 2026-12 기준으로 각 배포처에서 확인한 내용이며, 쓰기 전에 원문을 다시 확인해야 한다.

## 저장소에 들어 있지만 MIT가 아닌 것

| 경로 | 무엇인가 | 조건 |
|---|---|---|
| `provided/` | 수업에서 받은 제공 코드 원본 (p1~p4, environment.yml) | 저작권은 강의 제공자에게 있다. 수정하지 않고 비교용으로 두었다 |
| `colab/gvhmr_batch.py` | GVHMR 데모 코드를 고쳐 여러 영상 처리, 사람 고르기, 추적 잇기를 붙인 것 | GVHMR 라이선스를 따른다: 교육·연구·비영리 목적만, 고친 코드도 오픈소스로 공개해야 하고 상업 이용 금지 |
| `data/raw_keypoints*`, `data/test_keypoints*`, `data/test2_keypoints*` | 유튜브 영상에서 뽑은 관절 좌표 | 영상의 저작권은 각 채널에 있다. 영상은 올리지 않았고 주소와 구간만 `sources.csv`에 적었다. 좌표는 연구·교육 목적으로만 공개한다. 문제가 되면 지운다 |
| `data/aist_gt*` | AIST++ 3D 관절 좌표와 카메라 파라미터의 부분집합 | CC BY 4.0, Google LLC. 출처는 아래 |
| `data/aist_keypoints*`, `data/gvhmr_out`, `data/gemx_out` | AIST 춤 영상에서 MediaPipe, GVHMR, GEM-X로 뽑은 결과 | 영상은 AIST Dance DB 약관상 재배포 금지라 올리지 않았다. 추정 결과만 연구용으로 둔다 |
| `data/mads_gt` | MADS 가라테·태극권 모캡 정답의 부분집합(관절 변환) | MADS 배포본의 BSD 형식 라이선스(재배포 허용, 저작권 표시 유지). `data/mads_gt/COPYRIGHT.txt`에 원문을 두었다 |
| `data/mads_keypoints`, `data/gvhmr_out/mads`, `data/gemx_out/mads` | MADS 영상에서 MediaPipe, GVHMR, GEM-X로 뽑은 결과 | 영상과 원본 zip은 올리지 않았다 |
| `data/kimodo_raw*` | Kimodo로 만든 합성 동작과 문장 벡터 | 생성 결과물. NVIDIA Open Model License는 출력물의 소유권을 주장하지 않는다. 문장 벡터는 Llama 3 기반 인코더로 만들었다 |

## 실행에 쓰는 소프트웨어와 모델

| 이름 | 쓰는 곳 | 코드 | 가중치 | 상업 이용 | 받는 곳 |
|---|---|---|---|---|---|
| MediaPipe Pose 0.10.21 | 관절 추출 (분류기 입력) | Apache 2.0 | Apache 2.0 | 가능 | `pip install mediapipe` |
| PyTorch, NumPy, OpenCV, Matplotlib, pandas, SciPy | 학습과 분석 | BSD / Apache 2.0 계열 | | 가능 | `requirements.txt` |
| Kimodo (NVIDIA) | 합성 발차기 생성 | Apache 2.0 | NVIDIA Open Model License (SOMA 모델) | 가능 | github.com/nv-tlabs/kimodo |
| GEM-X (NVIDIA) | 캡처 파이프라인 기본 추정기 | Apache 2.0 (손 처리 일부 파일은 OpenMDW-1.1) | NVIDIA Open Model License + SAM License (백본이 Meta SAM 3D Body에서 시작) | 가능 | github.com/NVlabs/GEM-X, huggingface.co/nvidia/GEM-X |
| GEM-X 기본 사람 검출기 (YOLOX, HumanArt로 학습) | GEM-X 안 | | NVIDIA도 조건을 보장하지 않는다고 밝힘 | 불확실 | OpenMMLab 배포본. COCO로 학습한 YOLOX로 바꿀 수 있다 |
| SOMA-X (NVIDIA) | GEM-X와 Kimodo의 몸 모델, BVH 뼈대 | Apache 2.0 | Apache 2.0 | 가능 | github.com/NVlabs/SOMA-X |
| GVHMR | 비교용 추정기 (선택) | 교육·연구·비영리 전용 | 같음 | 불가 | github.com/zju3dv/GVHMR |
| SMPL, SMPL-X 몸 모델 | GVHMR 실행에만 필요 | | 비상업, 재배포 금지 | 불가 | smpl.is.tue.mpg.de, smpl-x.is.tue.mpg.de 에서 직접 가입 후 받기 |
| Video Depth Anything-Small | 깊이 지도 실험 (6.3) | Apache 2.0 | Apache 2.0 (Small만. Base·Large는 CC BY-NC 4.0) | 가능 | github.com/DepthAnything/Video-Depth-Anything |
| Llama 3 8B Instruct (LLM2Vec) | Kimodo 문장 벡터를 새로 만들 때만 | | Meta Llama 3 License | 조건부 가능 | Hugging Face에서 접근 승인 |

정리하면, 캡처 파이프라인을 MediaPipe 또는 GEM-X + 내 후처리(높이 복원, 공중 판정, 발 미끄러짐 보정, BVH 내보내기)로만 쓰면 비상업 조건이 붙는 부분이 없다. GVHMR과 SMPL 계열을 쓰는 경로만 비상업 전용이다. GEM-X의 기본 사람 검출기는 조건이 불확실하므로 상업적으로 쓸 때는 바꾸는 것이 안전하다.

## 데이터 출처

- AIST++: Li, Yang, Ross, Kanazawa, "AI Choreographer: Music Conditioned 3D Dance Generation with AIST++", ICCV 2021. 주석은 Google LLC, CC BY 4.0 (google.github.io/aistplusplus_dataset).
- AIST Dance Video Database: Tsuchida, Fukayama, Hamasaki, Goto, ISMIR 2019 (aistdancedb.ongaaccel.jp). 연구용 이용 신청 후 받아 추출에만 썼다. 영상은 재배포 금지라 올리지 않았다.
- MADS: Zhang, Liu, Zhou, Leung, Chan, "Martial Arts, Dancing and Sports Dataset: a Challenging Stereo and Multi-View Dataset for 3D Human Pose Estimation", Image and Vision Computing 61:22-39, 2017 (visal.cs.cityu.edu.hk/research/mads). Copyright (c) 2017 Weichen Zhang, Antoni Chan, City University of Hong Kong.
- 가라테 마커 데이터 (6.4 높이 복원 검증): figshare, doi:10.6084/m9.figshare.12315629. 원본은 올리지 않았고 계산 결과만 `results/capture/`에 있다.
- 태권도 영상: 유튜브 공개 영상. 주소, 구간, 채널은 `sources.csv`. 영상은 올리지 않았다.

## Inter 글꼴 (assets/fonts)
데모 영상(`scripts/s8_demo_overlay.py`)의 글자에 쓴다. Inter 4.1, The Inter Project Authors, SIL Open Font License 1.1 (`assets/fonts/OFL.txt`). 받은 곳: https://github.com/rsms/inter
