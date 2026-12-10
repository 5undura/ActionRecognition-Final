# 데이터셋 영상별 표 (s14_dataset_table.py로 생성)

발차기 윈도우 = 발목이 엉덩이 아래 0.4m보다 위로 올라간 30프레임 윈도우. 왼발 비율 = 발차기 윈도우 중 왼발이 더 높이 올라간 비율.

| 용도 | 클래스 | 영상 id | 채널 | 길이(초) | fps | 윈도우 | 발차기 윈도우 | 왼발 비율 | 메모 |
|---|---|---|---|---|---|---|---|---|---|
| 학습·검증 | front | 8gKvAQPWbKE | Nora TKD | 30 | 30 | 56 | 50 | 0.72 | ap chagi step by step; auto segment |
| 학습·검증 | front | BSUPraGS_vo | Champions Taekwondo Acad | 15 | 30 | 28 | 22 | 0.00 | TKD front kick tutorial; auto segment |
| 학습·검증 | front | D01r29wCzwI | Ginger Ninja Trickster | 90 | 30 | 178 | 36 | 0.47 | TKD front snap kick tutorial |
| 학습·검증 | front | Fm79KIjEWnk | Andrews Garage Dojo | 48 | 30 | 95 | 14 | 0.21 | ap chagi |
| 학습·검증 | front | J9-rbwBuPas | Black Belt Academy of Le | 81 | 30 | 135 | 130 | 0.55 | TKD class 004 front snap kick; auto segm |
| 학습·검증 | front | JqMfO09FZ-A | Arizona First Taekwondo | 17 | 25 | 27 | 19 | 0.00 | World Taekwondo front kick tutorial; aut |
| 학습·검증 | front | jmZgJXwHNQY | Taekwondo Guide | 13 | 25 | 20 | 19 | 0.11 | basic kicks |
| 학습·검증 | front | lq5NkYgVprQ | TaekwondoShawn | 29 | 30 | 56 | 32 | 0.06 | fundamentals |
| 학습·검증 | front | rDAIlfTFDqU | Howcast | 10 | 24 | 14 | 3 | 0.00 | Howcast Taekwondo Training front kick; a |
| 학습·검증 | roundhouse | 8lBPVBXWejA | Nora TKD | 15 | 24 | 22 | 14 | 0.00 | dollyo chagi practice; auto segment |
| 학습·검증 | roundhouse | BZmIA4Sseco | Howcast | 22 | 24 | 33 | 20 | 0.15 | Howcast Taekwondo Training roundhouse; a |
| 학습·검증 | roundhouse | J787Ia8Lxy4 | NXG HQ | 52 | 30 | 102 | 17 | 0.00 | dollyo chagi |
| 학습·검증 | roundhouse | OX5FS_E6xs0 | wootaekwon | 10 | 30 | 18 | 18 | 0.94 | round house kick tutorial; auto segment |
| 학습·검증 | roundhouse | YANw1yTjDeY | Ginger Ninja Trickster | 90 | 30 | 178 | 55 | 0.02 | turning kick tutorial |
| 학습·검증 | roundhouse | bmTVYlFzEyI | Taekwondo Guide | 51 | 30 | 98 | 54 | 0.44 | roundhouse kick; auto segment |
| 학습·검증 | roundhouse | mCq88uV_JpA | Howcast | 14 | 24 | 21 | 5 | 1.00 | hop step roundhouse |
| 학습·검증 | tornado | RlxAAeqyAmA | 더스페셜태권도 | 12 | 30 | 23 | 16 | 1.00 | 540 kick |
| 학습·검증 | tornado | SB7yobt82GA | Alex Wong | 32 | 24 | 50 | 5 | 1.00 | tornado/360 tutorial |
| 학습·검증 | tornado | Y1rmsLtq96Y | Champions Taekwondo Acad | 32 | 30 | 62 | 44 | 0.48 | tutorial one take |
| 학습·검증 | tornado | dJcLrZRc1Bc | pdbtkd | 35 | 30 | 69 | 31 | 0.55 | same clip as post-processing assignment |
| 학습·검증 | tornado | f-IQXcHxYeo | Smile With Khushi | 38 | 25 | 61 | 33 | 0.36 | doolgae chagi for beginners; auto segmen |
| 학습·검증 | tornado | oU3yIVx0qK0 | 차차차태권도 | 90 | 30 | 149 | 63 | 0.76 | 540 kick 4 steps |
| 학습·검증 | tornado | oVhVn1Qm9M0 | US National Taekwondo Ac | 90 | 30 | 179 | 33 | 0.73 | tutorial |
| test | front | AL09XBAL4i8 | TaekwonWoo | 53 | 30 | 76 | 55 | 0.93 | 태권도 앞차기; auto segment |
| test | front | HbwytHgSwkY | JYMOON TAEKWONDO | 23 | 30 | 44 | 32 | 0.00 | basic kick front kick; auto segment |
| test | front | ygieODPCCxs | Boteps Taekwondo | 8 | 30 | 15 | 15 | 0.00 | 11강 앞차기; auto segment |
| test | roundhouse | FPozpj1QVaA | Boteps Taekwondo | 6 | 30 | 10 | 9 | 0.00 | 13강 돌려차기; auto segment |
| test | roundhouse | dGQuQbhrFKo | JYMOON TAEKWONDO | 18 | 30 | 34 | 26 | 0.27 | basic kick round house; auto segment |
| test | roundhouse | f8G9l5L7T24 | JR School of Taekwondo | 6 | 30 | 11 | 10 | 0.90 | turning kick |
| test | roundhouse | fWlibj8awtI | TaekwonWoo | 35 | 30 | 39 | 32 | 0.88 | 태권도 돌려차기; auto segment |
| test | tornado | 2KQ0vEB4oNk | TaekwonWoo | 23 | 30 | 42 | 38 | 0.74 | tornado kick tutorial; auto segment |
| test | tornado | RHvPB8NLPsg | HanKuk Taekwondo | 9 | 30 | 17 | 5 | 0.60 | 540 triple kick |

## 제외한 영상
| 클래스 | 영상 id | 채널 | 이유 |
|---|---|---|---|
| front_kick | VGdFB19ILq8 | World Taekwondo | 격파 시범: 송판 잡은 사람 여러 명, 차는 사람이 멀고 작음 → 발차기 윈도우 0% |
| roundhouse_kick | C8rZzVGrfwI | Black Belt Samery | 자동으로 고른 구간에 가만히 서 있는 장면만 있음 (미리보기 확인) |
| tornado_kick | NMICZNCv4hE | Ginger Ninja Trickster | 연령 제한 영상이라 로그인 없이 내려받을 수 없음 |
| tornado_kick | paDrqA1LwUM | Samsung Sports | 발차기와 상관없는 장면이 많고 다른 사람도 나옴 (미리보기 확인) |
| tornado_kick | nej_ZWn9T3g | 이동희실전태권도 | 다른 사람이 많이 나옴 (미리보기 확인) |
| tornado_kick | wXUdnSIIe0M | KANG`S TV | 자동 구간 선택에서 발목이 엉덩이 아래 0.4m보다 높이 올라간 장면이 한 번도 없음 (최대 -0.51m) |
