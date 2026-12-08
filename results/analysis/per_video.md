# 영상별 분석 (교차검증, 발차기 윈도우, 9번 평균 확률로 판정)

| 모델 | 윈도우 기준 BA | 95% 구간 (영상 부트스트랩) | 영상 단위 BA | 앞차기 | 돌려차기 | 돌개차기 (영상 평균) |
|---|---|---|---|---|---|---|
| R0_mlp_raw | 0.364 | 0.26 ~ 0.47 | 0.388 | 0.14 | 0.40 | 0.62 |
| R7_cnn_raw | 0.477 | 0.30 ~ 0.63 | 0.451 | 0.29 | 0.39 | 0.67 |
| K1_synth_all | 0.532 | 0.34 ~ 0.69 | 0.505 | 0.34 | 0.46 | 0.72 |

## 영상별 발차기 윈도우 정답률

| 클래스 | 영상 | 발차기 윈도우 | R0_mlp_raw | R7_cnn_raw | K1_synth_all |
|---|---|---|---|---|---|
| front | U3KxTSadA7A | 74 | 0.18 | 0.85 | 0.97 |
| front | lq5NkYgVprQ | 32 | 0.03 | 0.06 | 0.06 |
| front | jmZgJXwHNQY | 19 | 0.26 | 0.37 | 0.37 |
| front | Fm79KIjEWnk | 14 | 0.29 | 0.29 | 0.36 |
| front | D01r29wCzwI | 36 | 0.11 | 0.17 | 0.25 |
| front | aWjz5NgzhTw | 7 | 0.00 | 0.00 | 0.00 |
| roundhouse | rERjXT_2xTo | 34 | 0.47 | 0.50 | 0.79 |
| roundhouse | Bp_QVO7kYtg | 50 | 0.00 | 0.00 | 0.00 |
| roundhouse | J787Ia8Lxy4 | 17 | 0.65 | 0.76 | 0.29 |
| roundhouse | mCq88uV_JpA | 5 | 0.40 | 0.20 | 0.60 |
| roundhouse | YANw1yTjDeY | 55 | 0.47 | 0.49 | 0.62 |
| tornado | oU3yIVx0qK0 | 63 | 0.81 | 0.76 | 0.70 |
| tornado | Y1rmsLtq96Y | 44 | 0.48 | 0.52 | 0.55 |
| tornado | dJcLrZRc1Bc | 31 | 0.26 | 0.29 | 0.29 |
| tornado | b0kc_Xu7qQQ | 26 | 0.96 | 0.92 | 0.92 |
| tornado | RlxAAeqyAmA | 16 | 0.75 | 0.81 | 1.00 |
| tornado | SB7yobt82GA | 5 | 0.80 | 1.00 | 1.00 |
| tornado | oVhVn1Qm9M0 | 33 | 0.30 | 0.39 | 0.58 |
