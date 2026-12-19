# mocap: 영상 하나 → BVH (모션 캡처)

보고서 6장(추가 연구)에서 고른 캡처 파이프라인을 한 명령으로 묶은 폴더다. 분류 과제(1~5장)와는 별개이고, 분류기 입력과 최종 모델은 MediaPipe 그대로다.

| 파일 | 하는 일 |
|---|---|
| `run.py` | 전체 실행 (영상 → BVH) |
| `postprocess.py` | 높이 복원, 공중 판정, 디딤 판정, 발 미끄러짐 보정 |
| `retarget.py` | SOMA 뼈대 → Mixamo 22관절 |
| `preview.py` | 원본 위에 뼈대를 그린 확인용 영상 |

명령은 저장소 최상위 폴더에서 실행한다.

6장에서 고른 캡처 파이프라인을 한 명령으로 묶었다 (`mocap/run.py`). MediaPipe 2D, 사람 고르기(COCO YOLOX + 추적 + MediaPipe 겹침), GEM-X 3D, 높이 복원과 공중 판정(규칙 c, 공중 구간 앞뒤 잇기 ce), C1 디딤 판정과 발 미끄러짐 보정, BVH 쓰기 순서다. GVHMR과 SMPL은 쓰지 않아서 비상업 조건이 붙는 부품이 없다.

준비 (전체 실행에만 필요, 후처리만은 `requirements.txt`로 충분하다)
- run.py를 돌리는 환경: `requirements.txt` (MediaPipe, numpy, scipy, pandas, OpenCV).
- GEM-X: github.com/NVlabs/GEM-X 저장소와 가중치, 그 가상환경(PyTorch, CUDA). 설치와 필요한 파일은 `colab/gemx_batch.py` 위쪽 설명과 `docs/mocap/mocap_gemx.md`.
- 사람 검출기: COCO로 학습한 YOLOX-X ONNX (`yolox_x.onnx`, YOLOX 0.1.1rc0 릴리스, Apache-2.0, sha256 c892d7aa...). 저장소에는 넣지 않았다.
- 사람 고르기의 검출을 GPU로 돌리려면 onnxruntime-gpu가 있는 환경이 필요하다. GEM-X 환경에는 CPU 빌드만 있어서, 그 패키지를 그대로 쓰는 별도 가상환경에 onnxruntime-gpu 1.23.2(CUDA 12 빌드)를 얹어 `--track-python`으로 넘겼다(`docs/mocap/mocap_person_speed.md`). 이런 환경이 없으면 `--track-providers cpu`를 준다. 결과는 같고 이 단계가 약 10배 느리다.

```bash
# 전체 (NVIDIA GPU)
python mocap/run.py 영상.mp4 --out out/ --gemx-dir <GEM-X 폴더> --gemx-python <GEM-X 가상환경 python> \
    --track-python <onnxruntime-gpu 환경 python> --detector <yolox_x.onnx>

# 후처리만 (GEM-X 결과가 있을 때, GPU 없이)
python mocap/run.py --from-gemx data/gemx_out/aist/gBR_sBM_c01_d04_mBR0_ch01.npz \
    --mediapipe data/aist_keypoints/fps30/gBR_sBM_cAll_d04_mBR0_ch01.npz --out out/
```
- 결과: `<이름>.bvh` (SOMA 뼈대, 손가락 제외 29관절), `<이름>_mixamo.bvh` (같은 동작을 Mixamo 이름 22관절로. T자세, +Y 위, +Z 앞이라 Mixamo 캐릭터나 Unity Humanoid에 입히기 쉽다. 목 두 마디를 하나로 합쳐 머리 위치가 최대 2cm쯤 다르고 나머지 관절은 같다), `<이름>_preview.mp4` (원본 위에 뼈대를 그린 확인용 영상. 디딘 발은 초록, 아니면 빨강, 공중은 AIR), `<이름>_joints.npz` (MediaPipe 33관절 세계 좌표, 디딤·공중 여부, GEM-X 접촉 확률), `<이름>_report.json` (디딤 비율, 옮긴 양, BVH 왕복 오차, 경고).
- 옵션: `--contact c2` (GEM-X 접촉 확률로 디딤 판정), `--no-select` (한 사람만 나오는 영상), `--fingers`, `--skeletons` (빈 값이면 SOMA만), `--no-preview`, `--stages` (일부 단계만). 중간 결과는 `out/work/`에 남고 다시 돌리면 끝난 단계는 건너뛴다.
- 후처리는 보고서 6.7의 C1F1에 6.4 끝의 높이 규칙 ce를 쓴다. 공중 프레임이 없는 영상은 6.7의 C1F1과 같은 BVH가 나온다 (`tests/test_mocap.py`에서 바이트 단위로 확인).
- 60초 넘는 영상은 GEM-X를 50초 조각으로 나눠 돌리고, 겹친 구간의 세계 좌표로 뒤 조각을 앞 조각에 맞춰 잇는다(`--align-chunks`). 맞추기 전에는 조각 경계에서 골반이 65~243cm 튀었고 맞춘 뒤에는 1~2cm였다 (`results/capture/mocap_chunk_align.md`). 조각마다 따로 나오는 몸 모양·크기는 첫 조각 값으로 하나로 정해 모든 조각에 넣는다(`--shared-shape S2`). 그래서 BVH 뼈 길이가 조각 경계에서 바뀌지 않는다(AIST++ 8시퀀스에서 뼈 길이 흔들림 최대 5.2mm → 0.0003mm, MPJPE 차이 -0.2mm, `results/capture/mocap_shared_shape.md`).
- 카메라는 고정으로 가정한다(기본 `--camera static`). `--camera background`는 GEM-X가 배경 특징점으로 카메라 회전을 추정해 쓰게 한다. AIST++에서 잘라 만든 팬·줌 영상으로 확인했더니 팬의 골반 경로 오차는 1cm 줄었지만 발 미끄러짐은 줄지 않았고, 줌은 좋아지지 않아 기본으로 하지 않았다(`results/capture/mocap_camera.md`).
- 시간 (RTX 5090): 14초짜리 480p 영상이 약 1분(MediaPipe 9초, 사람 고르기 9초, GEM-X 36초, 후처리 1초 미만)이었다. 실제 영상 확인은 `results/capture/mocap_cli_check.md`, `person_speed.md`, 예시 BVH는 `results/bvh/mocap_cli/`.
