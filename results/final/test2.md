# test2 평가 (한 번만, 모델 확정 후)

| 모델 | 발차기 윈도우 정답률 (클래스별) | 맞힌 영상 (3모델 평균 판정) |
|---|---|---|
| final_mlp_raw_baseline | 앞차기 0.077, 돌려차기 0.714 | 1 / 3 |
| final_cnn_raw | 앞차기 0.09, 돌려차기 0.627 | 1 / 3 |
| final_cnn_raw_kimodo | 앞차기 0.936, 돌려차기 0.603 | 2 / 3 |
| final_cnn_xy_ens | 앞차기 0.795, 돌려차기 0.706 | 2 / 3 |

| 모델 | 영상 | 정답 | 판정 | 확률 (앞차기/돌려차기/돌개차기) |
|---|---|---|---|---|
| final_mlp_raw_baseline | qSnCZkCyn4A_40-100.0 | 앞차기 | 돌려차기 | 0.14 / 0.59 / 0.27 |
| final_mlp_raw_baseline | NAzzpTtQE50_120-200.0 | 돌려차기 | 돌려차기 | 0.21 / 0.76 / 0.04 |
| final_mlp_raw_baseline | fxLBRXaq0Vs_3-28.0 | 돌려차기 | 앞차기 | 0.46 / 0.25 / 0.30 |
| final_cnn_raw | qSnCZkCyn4A_40-100.0 | 앞차기 | 돌려차기 | 0.13 / 0.62 / 0.25 |
| final_cnn_raw | NAzzpTtQE50_120-200.0 | 돌려차기 | 돌려차기 | 0.17 / 0.79 / 0.04 |
| final_cnn_raw | fxLBRXaq0Vs_3-28.0 | 돌려차기 | 돌개차기 | 0.30 / 0.08 / 0.62 |
| final_cnn_raw_kimodo | qSnCZkCyn4A_40-100.0 | 앞차기 | 앞차기 | 0.80 / 0.13 / 0.07 |
| final_cnn_raw_kimodo | NAzzpTtQE50_120-200.0 | 돌려차기 | 돌려차기 | 0.14 / 0.80 / 0.06 |
| final_cnn_raw_kimodo | fxLBRXaq0Vs_3-28.0 | 돌려차기 | 돌개차기 | 0.39 / 0.10 / 0.51 |
| final_cnn_xy_ens | qSnCZkCyn4A_40-100.0 | 앞차기 | 앞차기 | 0.61 / 0.25 / 0.14 |
| final_cnn_xy_ens | NAzzpTtQE50_120-200.0 | 돌려차기 | 돌려차기 | 0.17 / 0.65 / 0.17 |
| final_cnn_xy_ens | fxLBRXaq0Vs_3-28.0 | 돌려차기 | 돌개차기 | 0.12 / 0.20 / 0.68 |
