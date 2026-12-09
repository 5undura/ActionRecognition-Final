# 실습실 PC의 Claude Code에 줄 프롬프트 (gpu_rerun_all.py 다음 단계)

아래 상자 안을 그대로 붙여 넣는다.

```
C:\3DMoCap\ActionRecognition-Final 저장소에서 작업해. 답은 한국어로.

지금 scripts\gpu_rerun_all.py 가 돌고 있거나 막 끝났어. 순서대로 해 줘.

1. gpu_rerun_all.py 가 아직 돌고 있으면 끝날 때까지 기다려. 끝났으면 출력 마지막에 "전부 끝"이 있는지 확인하고,
   "멈춤:" 이나 "실패" 가 있었으면 그 단계와 오류를 정리해서 나한테 보여 주고 4번으로 넘어가.
   (GEM-X나 GVHMR 가상환경이 없어서 멈춘 거면 오류가 아니라 그 단계만 빠진 거라고 적어 줘.)

2. 먼저 git pull 로 최신 코드를 받아 (내가 다른 곳에서 결과를 계속 올리고 있음, 충돌 나면 멈추고 알려 줘).
   그다음 GPU로 ST-GCN·Transformer 실험 5개를 돌려. CPU로는 너무 느려서 여기로 옮긴 거야.
     cd scripts
     ..\.venv\Scripts\activate
     python rerun_cpu.py --skip-data --device cuda --jobs 1 --only G_stgcn_s G_stgcn_l G_stgcn_synth G_tf_l G_tf_synth
   실험마다 results\cv\<태그>.rerun.log 에 진행이 남아. 실패하면 로그 끝부분을 보여 줘.

3. 결과를 올려. 커밋 작성자는 5undura, 커밋 메시지에 AI 공동 작성자 줄은 넣지 마.
     cd ..
     git add results/cv sources.csv
     git add -f data/raw_keypoints_gemx data/test_keypoints_gemx data/raw_keypoints_hmr data/test_keypoints_hmr
     git -c user.name=5undura commit -m "태권도 데이터셋 GPU 실험 결과"
     git push
   없는 폴더 때문에 git add -f 가 실패하면 있는 폴더만 넣어.
   results/cv 의 *_runs.npz 는 .gitignore 라 안 올라가. Z0_g, Z1_g, Z7b_g, Z7v_g, Zc0_g, Zcj_g, Zcb_g, Zcv_g 의 _runs.npz 를
   바탕화면의 runs_for_upload 폴더에 복사해 둬 (내가 따로 옮길 거야).

4. 마지막으로 무엇이 끝났고 무엇이 빠졌는지 표로 정리해 줘. results/cv/Z_compare_g.md, E_compare.md, T_compare.md 가 있으면
   그 안의 판정 줄도 같이 보여 줘.

지키는 것:
- 유튜브 영상(data/source_videos, raw_videos, test_videos, kick_videos)은 절대 git에 올리지 마.
- MotionPostProcessing 저장소는 건드리지 마.
- MotionBERT(Z9)는 돌리지 마 (받은 코드를 내가 직접 확인해야 함).
- 코드를 고쳐야 할 것 같으면 고치기 전에 무엇을 왜 바꾸는지 먼저 물어봐.
- 다 끝나면 영상 폴더 지우는 명령(docs/gpu_rerun_all.md 6절)은 내가 확인한 뒤에 할 테니 실행하지 말고 보여만 줘.
```
