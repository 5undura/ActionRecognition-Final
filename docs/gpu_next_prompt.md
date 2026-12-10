# 실습실 PC의 Claude Code에 줄 프롬프트 (2차, 2026-12-10)

아래 상자 안을 그대로 붙여 넣는다.

```
C:\3DMoCap\ActionRecognition-Final 저장소에서 작업해. 답은 한국어로.

1. git pull 로 최신 코드를 받아 (충돌 나면 멈추고 알려 줘).

2. 저장소 가상환경으로 차는 사람 고르기(sel)와 그 입력의 분류 실험(cv2)을 돌려.
     cd scripts
     ..\.venv\Scripts\activate
     python gpu_rerun_all.py --steps stage sel cv2
   - stage 에서 영상이 없다고 멈추면 python gpu_rerun_all.py --steps videos 를 먼저 돌리고 다시 해.
   - sel 은 C:\3DMoCap\yolox_coco\yolox_x.onnx 와 C:\3DMoCap\gemx_env 가 필요해. 없으면 무엇이 없는지 알려 줘.

3. GVHMR 확인. C:\3DMoCap\GVHMR, C:\3DMoCap\gvhmr_env, GVHMR\inputs\checkpoints 안의 body_models(SMPL, SMPL-X)와
   gvhmr 체크포인트가 있는지 확인만 해.
   - 다 있으면:  python gpu_rerun_all.py --steps gvhmr convert cv
     (예전 data\gvhmr_out 은 gvhmr_out_old 로 자동으로 옮겨지고 새로 만든다. 사람 고르기 켠 것과 잇기까지 켠 것 두 번 돈다)
   - 하나라도 없으면 설치하거나 다른 데서 받지 말고, 없는 것 목록만 보여 줘. SMPL 파일은 라이선스 때문에 내가 직접 받아야 해.

4. 결과를 올려. 커밋 작성자는 5undura, 커밋 메시지에 AI 공동 작성자 줄은 넣지 마.
     cd ..
     git add results/cv results/capture results/gemx_track_mismatch_sel.csv
     git add -f data/gemx_out/train data/gemx_out/test data/gemx_boxes/sel
     git add -f data/raw_keypoints_gemx data/test_keypoints_gemx data/raw_keypoints_gemx_sel data/test_keypoints_gemx_sel
     git add -f data/gvhmr_out data/gvhmr_out_stitch data/raw_keypoints_hmr data/test_keypoints_hmr data/raw_keypoints_hmr_v3 data/test_keypoints_hmr_v3
     git -c user.name=5undura commit -m "GPU 실험 결과: 사람 고르기, GVHMR"
     git push
   없는 폴더 때문에 add 가 실패하면 있는 것만 넣어. 올리기 전에 git status 로 mp4 같은 영상 파일이 하나도 없는지 꼭 확인해.

5. 무엇이 끝났고 무엇이 빠졌는지 표로 정리하고, results/cv 의 E2_compare.md, T_compare.md 표 부분을 보여 줘.

지키는 것:
- 유튜브 영상(data/source_videos, raw_videos, test_videos, kick_videos)과 SMPL·SMPL-X 파일은 절대 git에 올리지 마.
- MotionPostProcessing 저장소는 건드리지 마.
- MotionBERT는 돌리지 마.
- 코드를 고쳐야 할 것 같으면 고치기 전에 무엇을 왜 바꾸는지 먼저 물어봐.
- 다 끝나도 영상 폴더와 gvhmr_out_old 지우는 건 하지 말고 명령만 보여 줘.
```

끝나면 이 컨테이너에서: s24로 GVHMR 어긋남 비율(_hmr, _hmr_v3), 공중 판정(s26), BVH 왕복(s25), 발 미끄러짐(s72), 높이 단계 통계를 새 영상으로 다시 계산한다.
