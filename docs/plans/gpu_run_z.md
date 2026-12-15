# GPU 컴퓨터에서 Z 실험 돌리기

Z 계획(`docs/plans/plan_accuracy_z.md`)의 공식 결과를 실습실 GPU 컴퓨터(윈도우)에서 낸다. 예전 S 실험(시드 30번)과 같은 방식이다.
예상 시간: RTX 5090 기준 설정 하나(39번)에 약 13분, 10개 설정이면 약 2시간 + 데이터 준비 몇 분.

## 1. 저장소 받기와 설치
```
cd C:\3DMoCap
git clone https://github.com/5undura/ActionRecognition-Final.git     (이미 있으면 git pull)
cd ActionRecognition-Final
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128     (GPU용 torch, 예전에 쓴 2.11.0+cu128과 같은 계열)
python -c "import torch; print(torch.cuda.is_available())"               (True 가 나와야 함)
```

## 2. 데이터 만들기 (영상 필요 없음, 저장소의 관절 좌표만 씀)
```
cd scripts
python s2_build_dataset.py --source raw
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise
python z0_build_img.py
```
z0_build_img.py 가 "world 윈도우가 데이터셋과 다름" 으로 멈추면 진행하지 말고 알려 줄 것.

## 3. 실행
```
python z_run_all.py
```
- 설정마다 `results/cv/<이름>_g.json`, `<이름>_g_runs.npz`, `<이름>_g.log` 가 생긴다. 중간에 끊겨도 다시 실행하면 끝난 것은 건너뛴다.
- 다 끝나면 `python z_compare.py --suffix _g` 로 표(`results/cv/Z_compare_g.md`)를 만든다.

## 3-1. 합친 설정 (조건부)
`Z_compare_g.md` 에서 Z1과 Z7이 둘 다 "채택"이면, 먼저 `git pull` 한 뒤:
```
python z_run_all.py --combo
python z_compare.py --suffix _g
```
시드 55~64로 깊이를 뺀 관절·뼈·속도 앙상블을 한 번만 판정한다. 하나라도 채택이 아니면 돌리지 않는다.

## 4. (선택) Z9 MotionBERT
인터넷에서 받은 코드를 실행하는 것이라 직접 확인하고 정한다. 과제 조건("PyTorch 분류기")에 맞는지는 교수님 확인이 필요할 수 있다.
```
cd ..\data
mkdir motionbert && cd motionbert
curl -L --create-dirs -o lib/model/DSTformer.py https://huggingface.co/walterzhu/MotionBERT/resolve/main/lib/model/DSTformer.py
curl -L --create-dirs -o lib/model/drop.py https://huggingface.co/walterzhu/MotionBERT/resolve/main/lib/model/drop.py
curl -L --create-dirs -o checkpoint/pretrain/MB_release/latest_epoch.bin https://huggingface.co/walterzhu/MotionBERT/resolve/main/checkpoint/pretrain/MB_release/latest_epoch.bin
curl -L -o LICENSE https://huggingface.co/walterzhu/MotionBERT/resolve/main/LICENSE
cd ..\..\scripts
```
두 .py 파일을 열어 모델 정의만 있는지 확인한다 (네트워크 접속, 파일 쓰기, os/subprocess 호출이 없어야 함). 가중치는 `weights_only=True` 로 읽어서 파일 안의 코드는 실행되지 않는다.
```
python z_run_all.py --motionbert --only Z9
python z_compare.py --suffix _g
```

## 5. 결과 보내기와 정리
- 커밋해서 올릴 것: `results/cv/Z*_g.json`, `results/cv/Z*_g.log`, `results/cv/Z_compare_g.md`, `results/cv/Z_compare_g.json`
  `*_runs.npz` 는 크기가 커서(설정당 수 MB) 커밋하지 말고 따로 보내 준다 (Z7 앙상블·Z8 계산에 다시 쓸 수 있게).
```
git add results/cv/Z*_g.json results/cv/Z*_g.log results/cv/Z_compare_g.*
git -c user.name=5undura commit -m "Z 결과 (GPU)"
git push
```
- 실습실 컴퓨터는 끝나면 `data/motionbert`, `.venv`, 저장소 폴더를 지우고 로그아웃한다.
