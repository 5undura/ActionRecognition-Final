# 영상별 분석 (교차검증, 발차기 윈도우, 9번 평균 확률로 판정)

| 모델 | 윈도우 기준 BA | 95% 구간 (영상 부트스트랩) | 영상 단위 BA | 앞차기 | 돌려차기 | 돌개차기 (영상 평균) |
|---|---|---|---|---|---|---|
| R0_mlp_raw | 0.379 | 0.29 ~ 0.47 | 0.391 | 0.39 | 0.32 | 0.46 |
| R7_cnn_raw | 0.425 | 0.31 ~ 0.53 | 0.450 | 0.44 | 0.41 | 0.50 |
| K1_synth_all | 0.451 | 0.35 ~ 0.57 | 0.504 | 0.51 | 0.44 | 0.57 |
| ZF_ens_s | 0.488 | 0.36 ~ 0.64 | 0.568 | 0.62 | 0.47 | 0.61 |

## 영상별 발차기 윈도우 정답률

| 클래스 | 영상 | 발차기 윈도우 | R0_mlp_raw | R7_cnn_raw | K1_synth_all | ZF_ens_s |
|---|---|---|---|---|---|---|
| front | lq5NkYgVprQ | 32 | 0.25 | 0.28 | 0.12 | 0.31 |
| front | D01r29wCzwI | 36 | 0.61 | 0.47 | 0.69 | 0.69 |
| front | J9-rbwBuPas | 130 | 0.23 | 0.10 | 0.15 | 0.08 |
| front | jmZgJXwHNQY | 19 | 0.58 | 0.58 | 0.53 | 0.58 |
| front | BSUPraGS_vo | 22 | 0.27 | 0.27 | 0.09 | 0.41 |
| front | JqMfO09FZ-A | 19 | 0.16 | 0.63 | 0.89 | 1.00 |
| front | rDAIlfTFDqU | 3 | 0.67 | 1.00 | 1.00 | 1.00 |
| front | Fm79KIjEWnk | 14 | 0.29 | 0.21 | 0.43 | 0.86 |
| front | 8gKvAQPWbKE | 50 | 0.46 | 0.40 | 0.64 | 0.68 |
| roundhouse | J787Ia8Lxy4 | 17 | 0.47 | 1.00 | 0.53 | 0.12 |
| roundhouse | mCq88uV_JpA | 5 | 0.40 | 0.40 | 0.80 | 1.00 |
| roundhouse | BZmIA4Sseco | 20 | 0.00 | 0.05 | 0.05 | 0.05 |
| roundhouse | YANw1yTjDeY | 55 | 0.42 | 0.65 | 0.58 | 0.73 |
| roundhouse | bmTVYlFzEyI | 54 | 0.43 | 0.46 | 0.48 | 0.54 |
| roundhouse | OX5FS_E6xs0 | 18 | 0.11 | 0.11 | 0.06 | 0.00 |
| roundhouse | 8lBPVBXWejA | 14 | 0.43 | 0.21 | 0.57 | 0.86 |
| tornado | SB7yobt82GA | 5 | 0.80 | 0.80 | 1.00 | 1.00 |
| tornado | f-IQXcHxYeo | 33 | 0.58 | 0.52 | 0.67 | 0.64 |
| tornado | Y1rmsLtq96Y | 44 | 0.18 | 0.50 | 0.45 | 0.25 |
| tornado | oU3yIVx0qK0 | 63 | 0.76 | 0.79 | 0.71 | 0.65 |
| tornado | dJcLrZRc1Bc | 31 | 0.26 | 0.26 | 0.29 | 0.39 |
| tornado | RlxAAeqyAmA | 16 | 0.38 | 0.31 | 0.38 | 0.38 |
| tornado | oVhVn1Qm9M0 | 33 | 0.27 | 0.30 | 0.48 | 0.97 |
