# 실습실 GPU 컴퓨터에서 실험 한 번에 다시 돌리기 (태권도 데이터셋, 2026-12-09)

태권도 영상만으로 데이터셋을 다시 만들어서(`docs/rerun_taekwondo.md`) GPU가 필요한 실험을 전부 다시 돌린다. CPU 실험은 따로 돌리고 있으므로 여기서는 GPU 실험만 한다.

| 단계 | 하는 일 | 예상 시간 (RTX 5090) |
|---|---|---|
| videos | 유튜브 영상 구간 35개 받기 | 10~20분 |
| data | 데이터셋, Kimodo 합성 변환, 화면 2D 윈도우 | 몇 분 |
| z | Z 실험 (시드 13 × 겹 배정 3, 10개 설정) + 합친 설정 (시드 10, 4개) | 약 2시간 30분 |
| stage | 추정기 입력 영상 복사 | 1분 |
| gemx | GEM-X로 발차기 영상 처리 | 30분 안팎 |
| gvhmr | GVHMR로 발차기 영상 처리 | 30분 안팎 |
| convert | 33관절로 바꾸고 데이터셋 만들기 | 몇 분 |
| cv | 같은 PC 기준 3개 + GEM-X 입력 3개 + GVHMR 입력 3개 (시드 10 × 겹 배정 3) | 약 1시간 |

전부 합쳐 5시간 안팎이다. 중간에 끊기면 같은 명령을 다시 실행하면 이어서 한다.

## 1. 저장소 받기와 설치

C:\3DMoCap 아래에 GEM-X, GVHMR, gemx_env, gvhmr_env 가 예전처럼 있어야 한다. 없으면 gemx, gvhmr 단계만 빼고 돌린다 (3절).

```
cd C:\3DMoCap
git clone https://github.com/5undura/ActionRecognition-Final.git
cd ActionRecognition-Final
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"
```

저장소가 이미 있으면 `git clone` 대신 `cd C:\3DMoCap\ActionRecognition-Final` 후 `git pull`. 마지막 줄이 True 여야 한다.

## 2. 실행

```
cd scripts
python gpu_rerun_all.py
```

영상 다운로드에서 "Sign in to confirm" 같은 오류로 멈추면 그 줄을 알려 줄 것.

## 3. GEM-X나 GVHMR이 없을 때

```
python gpu_rerun_all.py --steps videos data z
```

이것만 돌려도 Z 실험(최종 모델 근거)은 다시 나온다. GEM-X·GVHMR 좌표로 분류기를 학습한 비교(보고서 6.2)는 예전 데이터 결과로 남기고 그렇게 표시한다.

경로가 C:\3DMoCap 이 아니면 `--root D:/다른/폴더` 를 붙인다.

## 4. (선택) MotionBERT (Z9)

인터넷에서 받은 코드를 실행하는 것이라 `docs/gpu_run_z.md` 4절대로 파일을 받고 .py 두 개를 열어 확인한 뒤에만 한다.

```
python gpu_rerun_all.py --steps mb
```

## 5. 결과 올리기

```
cd ..
git add results/cv sources.csv
git add -f data/raw_keypoints_gemx data/test_keypoints_gemx data/raw_keypoints_hmr data/test_keypoints_hmr
git -c user.name=5undura commit -m "태권도 데이터셋 GPU 실험 결과"
git push
```

`results/cv/*_runs.npz` 는 .gitignore 에 있어서 올라가지 않는다. 앙상블을 다시 계산하려면 필요하니 `Z1_g_runs.npz`, `Z7b_g_runs.npz`, `Z7v_g_runs.npz`, `Z0_g_runs.npz`, `Zc*_g_runs.npz` 를 USB나 드라이브로 따로 보내 준다.

## 6. 정리 (실습실 컴퓨터)

```
cd C:\3DMoCap\ActionRecognition-Final
rmdir /s /q data\source_videos data\raw_videos data\test_videos data\kick_videos data\motionbert .venv
```

유튜브 영상은 남기지 않는다. 다 끝나면 저장소 폴더도 지우고 로그아웃한다.
