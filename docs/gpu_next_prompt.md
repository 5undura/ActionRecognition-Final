# 실습실 PC의 Claude Code에 줄 프롬프트 (2차 재실행, 2026-12-10)

1차(gpu_rerun_all.py 기본 단계와 ST-GCN·Transformer 5개)는 끝났다. 2차는 1차에서 빠진 GPU 실험이다.
계획은 docs/rerun_taekwondo.md 의 "2차 재실행 계획". 아래 상자 안을 그대로 붙여 넣는다.

```
C:\3DMoCap\ActionRecognition-Final 저장소에서 작업해. 답은 한국어로.

1. git pull 로 최신 코드를 받아 (충돌 나면 멈추고 알려 줘).

2. 차는 사람 고르기(sel)와 1차에서 빠진 GPU 실험(cv2)을 돌려.
     cd scripts
     ..\.venv\Scripts\activate
     python gpu_rerun_all.py --steps stage sel cv2
   stage 는 영상이 data\kick_videos 에 이미 있으면 금방 끝나. 영상이 없다고 멈추면 먼저 --steps videos 를 돌려.
   sel 은 C:\3DMoCap\yolox_coco\yolox_x.onnx 와 gemx_env 가 필요해. 없으면 무엇이 없는지 알려 주고 cv2 만 돌려.
   cv2 끝에 "GVHMR 새 좌표가 없어 hmr 실험 ... 건너뜀" 이 나오면 3번으로.

3. GVHMR 확인: C:\3DMoCap\GVHMR 폴더와 C:\3DMoCap\gvhmr_env 가 있는지, GVHMR\inputs\checkpoints 안에 body_models(SMPL, SMPL-X)와
   gvhmr 체크포인트가 있는지 확인만 해. 다 있으면
     python gpu_rerun_all.py --steps gvhmr convert cv cv2
   를 돌려. 하나라도 없으면 설치하거나 다른 곳에서 받지 말고, 무엇이 없는지 목록만 보여 줘.
   (SMPL 파일은 라이선스 때문에 내가 직접 받아야 해. 비공식 사이트에서 받으면 안 돼.)

4. 결과를 올려. 커밋 작성자는 5undura, 커밋 메시지에 AI 공동 작성자 줄은 넣지 마.
     cd ..
     git add results/cv results/gemx_track_mismatch_sel.csv results/capture/gemx_select.md results/capture/gemx_select.json
     git add -f data/raw_keypoints_gemx_sel data/test_keypoints_gemx_sel data/gemx_boxes/sel/person_track.csv
     git add -f data/raw_keypoints_hmr data/test_keypoints_hmr
     git -c user.name=5undura commit -m "태권도 데이터셋 2차 GPU 실험 결과"
     git push
   없는 파일 때문에 add 가 실패하면 있는 것만 넣어.

5. 무엇이 끝났고 무엇이 빠졌는지 표로 정리하고, results/cv 의 E2_compare.md, S_H_compare.md, T_compare.md,
   T_compare_drop20.md 가 있으면 표 부분을 보여 줘.

지키는 것:
- 유튜브 영상(data/source_videos, raw_videos, test_videos, kick_videos)은 절대 git에 올리지 마. SMPL·SMPL-X 파일도 마찬가지.
- MotionPostProcessing 저장소는 건드리지 마.
- MotionBERT(Z9)는 돌리지 마 (받은 코드를 내가 직접 확인해야 함).
- 코드를 고쳐야 할 것 같으면 고치기 전에 무엇을 왜 바꾸는지 먼저 물어봐.
- 다 끝나도 영상 폴더 지우는 명령(docs/gpu_rerun_all.md 6절)은 실행하지 말고 보여만 줘.
```
