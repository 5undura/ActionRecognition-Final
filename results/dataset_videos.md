# 데이터셋 영상별 표 (s14_dataset_table.py로 생성)

발차기 윈도우 = 발목이 엉덩이 아래 0.4m보다 위로 올라간 30프레임 윈도우. 왼발 비율 = 발차기 윈도우 중 왼발이 더 높이 올라간 비율.

| 용도 | 클래스 | 영상 id | 채널 | 길이(초) | fps | 윈도우 | 발차기 윈도우 | 왼발 비율 | 메모 |
|---|---|---|---|---|---|---|---|---|---|
| 학습·검증 | front | D01r29wCzwI | Ginger Ninja Trickster | 90 | 30 | 178 | 36 | 0.47 | TKD front snap kick tutorial |
| 학습·검증 | front | Fm79KIjEWnk | Andrews Garage Dojo | 48 | 30 | 95 | 14 | 0.21 | ap chagi |
| 학습·검증 | front | U3KxTSadA7A | TEAM KI | 49 | 25 | 80 | 74 | 0.00 | karate mae-geri (added 2026-11-27) |
| 학습·검증 | front | aWjz5NgzhTw | Howcast | 24 | 30 | 44 | 7 | 0.86 | karate front kick |
| 학습·검증 | front | jmZgJXwHNQY | Taekwondo Guide | 13 | 25 | 20 | 19 | 0.11 | basic kicks |
| 학습·검증 | front | lq5NkYgVprQ | TaekwondoShawn | 29 | 30 | 56 | 32 | 0.06 | fundamentals |
| 학습·검증 | roundhouse | Bp_QVO7kYtg | fightTIPS | 72 | 30 | 142 | 50 | 0.00 | muay thai roundhouse (added); first cut  |
| 학습·검증 | roundhouse | J787Ia8Lxy4 | NXG HQ | 52 | 30 | 102 | 17 | 0.00 | dollyo chagi |
| 학습·검증 | roundhouse | YANw1yTjDeY | Ginger Ninja Trickster | 90 | 30 | 178 | 55 | 0.02 | turning kick tutorial |
| 학습·검증 | roundhouse | mCq88uV_JpA | Howcast | 14 | 24 | 21 | 5 | 1.00 | hop step roundhouse |
| 학습·검증 | roundhouse | rERjXT_2xTo | unknown (biomechanics) | 25 | 30 | 49 | 34 | 0.00 | roundhouse explained |
| 학습·검증 | tornado | RlxAAeqyAmA | 더스페셜태권도 | 12 | 30 | 23 | 16 | 1.00 | 540 kick |
| 학습·검증 | tornado | SB7yobt82GA | Alex Wong | 32 | 24 | 50 | 5 | 1.00 | tornado/360 tutorial (added) |
| 학습·검증 | tornado | Y1rmsLtq96Y | Champions Taekwondo Acad | 32 | 30 | 62 | 44 | 0.48 | tutorial one take |
| 학습·검증 | tornado | b0kc_Xu7qQQ | unknown (cheat set up tu | 39 | 25 | 64 | 26 | 0.92 | outdoor tutorial (added) |
| 학습·검증 | tornado | dJcLrZRc1Bc | pdbtkd | 35 | 30 | 69 | 31 | 0.55 | same clip as post-processing assignment |
| 학습·검증 | tornado | oU3yIVx0qK0 | 차차차태권도 | 90 | 30 | 149 | 63 | 0.76 | 540 kick 4 steps |
| 학습·검증 | tornado | oVhVn1Qm9M0 | US National Taekwondo Ac | 90 | 30 | 179 | 33 | 0.73 | tutorial |
| test | front | 0KcjUUnD7Fg | kuro-obi world | 90 | 30 | 178 | 26 | 0.00 | karate mae-geri (other style) |
| test | front | _oZ9_3FFnZs | FIGHTCOACH.TV | 22 | 25 | 35 | 0 | - | muay thai front kick (added; same channe |
| test | front | l8m06qzbQPo | ITF lesson (channel unkn | 26 | 30 | 50 | 20 | 0.00 | Taekwon-Do lesson |
| test | roundhouse | 8fIblMEcMec | unknown (how to roundhou | 6 | 25 | 9 | 9 | 0.11 | short demo |
| test | roundhouse | BBSV6f2JNEA | FIGHTCOACH.TV | 24 | 25 | 34 | 25 | 0.56 | muay thai roundhouse (other style) |
| test | roundhouse | f8G9l5L7T24 | JR School of Taekwondo | 6 | 30 | 11 | 10 | 0.90 | turning kick |
| test | tornado | D3kQzD361uY | JADE XU | 14 | 25 | 21 | 10 | 0.90 | wushu tornado kick (other style) |
| test | tornado | RHvPB8NLPsg | HanKuk Taekwondo | 9 | 30 | 17 | 5 | 0.60 | 540 triple kick |

## 제외한 영상
| 클래스 | 영상 id | 채널 | 이유 |
|---|---|---|---|
| front_kick | vFVL81miTgQ | Howcast | 화면에 두 사람 (한 명은 서 있음) → MediaPipe가 서 있는 사람을 추적, 발차기 윈도우 0% |
| front_kick | VGdFB19ILq8 | World Taekwondo | 격파 시범: 송판 잡은 사람 여러 명, 차는 사람이 멀고 작음 → 발차기 윈도우 0% |
| roundhouse_kick | CeLD84vV5S0 | Alex Wong | 화면에 두 사람 (미트 잡은 사람 + 차는 학생) → 발차기 윈도우 0% |
| roundhouse_kick | PrAARwust9M | My Fight Gym | A2 experiment only (not adopted); kept for reproducibility of A2 |
| roundhouse_kick | cFXQbE_EHwc | Gabriel Varga | A2 experiment only (not adopted); kept for reproducibility of A2 |
