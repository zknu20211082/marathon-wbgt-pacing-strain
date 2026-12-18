## T1 within-runner slopes with wild cluster bootstrap

| model | N rows | G | estimate | paper 95% CI (CR1+DoF, t(G-1)) | WCR Rademacher p | WCR Rademacher 95% CI | WCR Webb p | WCR Webb 95% CI |
|---|---|---|---|---|---|---|---|---|
| Main: runner x city FE, LRPD25 (pp/degC) | 1,370,814 | 29 | +1.5521 | +1.290 to +1.814 | <0.0001 | +1.263 to +1.724 | 0.0004 | +1.259 to +1.723 |
| Continuous: second-half fade (%/degC) | 1,370,814 | 29 | +0.6002 | +0.519 to +0.682 | <0.0001 | +0.496 to +0.652 | <0.0001 | +0.496 to +0.652 |
| Pace-independent fixed 4 h exposure | 1,370,814 | 29 | +1.5576 | +1.275 to +1.841 | <0.0001 | +1.232 to +1.739 | 0.0005 | +1.229 to +1.738 |
| + year, rain, wind (age omitted) | 1,370,814 | 29 | +1.6730 | +1.447 to +1.899 | <0.0001 | +1.403 to +1.825 | <0.0001 | +1.399 to +1.824 |
| Excluding halted editions | 1,349,857 | 29 | +1.4143 | +1.304 to +1.524 | <0.0001 | +1.291 to +1.591 | <0.0001 | +1.293 to +1.574 |
| Exact-age/YOB links only | 544,852 | 12 | +1.4049 | +1.123 to +1.687 | 0.0005 | +0.875 to +1.665 | 0.0044 | +0.739 to +1.659 |
| Excluding 4 high-homonym-tail cities | 1,035,525 | 25 | +1.4259 | +1.223 to +1.629 | <0.0001 | +1.255 to +1.712 | <0.0001 | +1.260 to +1.700 |
| Low false-link cities (upper bound <=10%) | 519,225 | 20 | +1.4555 | +1.192 to +1.719 | <0.0001 | +1.212 to +1.900 | 0.0003 | +1.210 to +1.885 |
| Low false-link cities, excluding halted | 511,994 | 20 | +1.4831 | +1.252 to +1.715 | <0.0001 | +1.300 to +1.907 | 0.0002 | +1.291 to +1.887 |

## T2 threshold sweep (within-runner, same model)

| outcome | prevalence % | cool (<12 degC) baseline % | slope per degC | WCR Rademacher 95% CI | WCR Webb p | relative slope (% of cool baseline per degC) |
|---|---|---|---|---|---|---|
| Threshold LRPD10 | 61.70 | 54.90 | +1.909 | +1.713 to +2.330 | <0.0001 | +3.48 |
| Threshold LRPD15 | 47.12 | 39.83 | +2.019 | +1.772 to +2.260 | <0.0001 | +5.07 |
| Threshold LRPD20 | 34.64 | 27.76 | +1.850 | +1.594 to +1.972 | <0.0001 | +6.67 |
| Threshold LRPD25 | 24.65 | 18.92 | +1.552 | +1.263 to +1.724 | 0.0004 | +8.21 |
| Threshold LRPD30 | 17.08 | 12.62 | +1.216 | +0.906 to +1.419 | 0.0035 | +9.64 |
| Threshold LRPD35 | 11.63 | 8.32 | +0.917 | +0.625 to +1.118 | 0.0054 | +11.02 |
| Threshold LRPD40 | 7.85 | 5.50 | +0.674 | +0.424 to +0.852 | 0.0066 | +12.25 |
| Threshold LRPD50 | 3.60 | 2.43 | +0.346 | +0.192 to +0.458 | 0.0081 | +14.24 |
| Continuous late-race pace drop (last 12.2 km vs projected, %) | 16.98 | 14.53 | +0.702 | +0.577 to +0.766 | <0.0001 | — |

## T3 subgroup interactions

| interaction_family | interaction_term | scale | estimate | p_cluster_t_refit | published_estimate | published_p_cluster_t | published_p_holm | n_rows | n_cities | p_wild_rademacher | p_wild_webb | score_t | method | wild_ci_low | wild_ci_high | p_holm_wild_rademacher | p_holm_wild_webb | holm_family |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sex x WBGT (w/ City Slopes) | w_c:sex_f | log-OR/degC | -0.0038 | 0.6856 | -0.0038 | 0.6856 | 1.0000 | 249,968.00 | 32.00 | 0.7139 | 0.7254 | -0.4018 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Vapor Pressure e_a (+1 kPa, Continuous) x WBGT | w_c:ea_kpa | log-OR/degC | 0.0414 | 0.0010 | 0.0414 | 0.0010 | 0.0150 | 249,968.00 | 32.00 | 0.2007 | 0.1992 | 1.2327 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Vapor Pressure (e_a >=1.6 kPa) x WBGT | w_c:ea_hi | log-OR/degC | 0.0568 | 0.4750 | 0.0568 | 0.4750 | 1.0000 | 249,968.00 | 32.00 | 0.6451 | 0.6679 | 0.6041 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Ability Tier x WBGT (Multiplicative OR, w/ City Slopes) | w_c:C(ability_tier)[T.Moderate (4:45–5:30)] | log-OR/degC | 0.0047 | 0.3391 | 0.0047 | 0.3391 | 1.0000 | 249,968.00 | 32.00 | 0.3518 | 0.3527 | 0.9520 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Ability Tier x WBGT (Multiplicative OR, w/ City Slopes) | w_c:C(ability_tier)[T.Mid-Pack (5:30–6:15)] | log-OR/degC | -0.0073 | 0.2950 | -0.0073 | 0.2950 | 1.0000 | 249,968.00 | 32.00 | 0.3230 | 0.3230 | -1.0512 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Ability Tier x WBGT (Multiplicative OR, w/ City Slopes) | w_c:C(ability_tier)[T.Slow (>6:15/km)] | log-OR/degC | -0.0241 | 0.0039 | -0.0241 | 0.0039 | 0.0507 | 249,968.00 | 32.00 | 0.0101 | 0.0092 | -2.0514 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 0.1515 | 0.1380 | primary (16 tests) |
| Ability Tier x WBGT (Additive LPM pp/°C, w/ City Slopes) | w_c:C(ability_tier)[T.Moderate (4:45–5:30)] | pp/degC | 0.2352 | 0.0160 | 0.2352 | 0.0160 | 0.0480 | 249,968.00 | 32.00 | 0.0602 | 0.0574 | — | WCR (restricted wild cluster bootstrap), OLS | -0.0123 | 0.4841 | 0.1806 | 0.1722 | additive LPM ability (3 tests) |
| Ability Tier x WBGT (Additive LPM pp/°C, w/ City Slopes) | w_c:C(ability_tier)[T.Mid-Pack (5:30–6:15)] | pp/degC | 0.2268 | 0.0408 | 0.2268 | 0.0408 | 0.0816 | 249,968.00 | 32.00 | 0.1178 | 0.1128 | — | WCR (restricted wild cluster bootstrap), OLS | -0.0656 | 0.4775 | 0.2356 | 0.2256 | additive LPM ability (3 tests) |
| Ability Tier x WBGT (Additive LPM pp/°C, w/ City Slopes) | w_c:C(ability_tier)[T.Slow (>6:15/km)] | pp/degC | -0.1114 | 0.3517 | -0.1114 | 0.3517 | 0.3517 | 249,968.00 | 32.00 | 0.5349 | 0.5275 | — | WCR (restricted wild cluster bootstrap), OLS | -0.4564 | 0.2148 | 0.5349 | 0.5275 | additive LPM ability (3 tests) |
| Age Band x WBGT (All 32 Cities, w/ City Slopes) | w_c:C(age_band)[T.30–39] | log-OR/degC | 0.0082 | 0.1291 | 0.0082 | 0.1291 | 1.0000 | 249,968.00 | 32.00 | 0.2227 | 0.2235 | 1.2644 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Age Band x WBGT (All 32 Cities, w/ City Slopes) | w_c:C(age_band)[T.40–49] | log-OR/degC | 0.0139 | 0.0031 | 0.0139 | 0.0031 | 0.0434 | 249,968.00 | 32.00 | 0.0215 | 0.0186 | 2.1387 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 0.3010 | 0.2604 | primary (16 tests) |
| Age Band x WBGT (All 32 Cities, w/ City Slopes) | w_c:C(age_band)[T.50–59] | log-OR/degC | 0.0217 | 0.0000 | 0.0217 | 0.0000 | 0.0000 | 249,968.00 | 32.00 | 0.0017 | 0.0023 | 2.4987 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 0.0272 | 0.0368 | primary (16 tests) |
| Age Band x WBGT (All 32 Cities, w/ City Slopes) | w_c:C(age_band)[T.≥60] | log-OR/degC | 0.0117 | 0.0505 | 0.0117 | 0.0505 | 0.6060 | 249,968.00 | 32.00 | 0.0455 | 0.0439 | 1.9683 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 0.5916 | 0.5708 | primary (16 tests) |
| Age Band x WBGT (All 32 Cities, w/ City Slopes) | w_c:C(age_band)[T.Unknown] | log-OR/degC | 0.0121 | 0.2901 | 0.0121 | 0.2901 | 1.0000 | 249,968.00 | 32.00 | 0.3565 | 0.3562 | 0.9527 | Wild score bootstrap (Kline-Santos), restricted logit | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Climate Zone x WBGT (2-Stage Multi-Ed Cities) | Humid Continental | 2-stage city log-OR diff | -0.0151 | — | -0.0151 | 0.6923 | 1.0000 | — | — | 0.6923 | 0.6923 | — | exact permutation (unchanged) | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Climate Zone x WBGT (2-Stage Multi-Ed Cities) | Humid Subtropical | 2-stage city log-OR diff | -0.0368 | — | -0.0368 | 0.1479 | 1.0000 | — | — | 0.1479 | 0.1479 | — | exact permutation (unchanged) | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Climate Zone x WBGT (2-Stage Multi-Ed Cities) | Mediterranean / Warm | 2-stage city log-OR diff | -0.0346 | — | -0.0346 | 0.3291 | 1.0000 | — | — | 0.3291 | 0.3291 | — | exact permutation (unchanged) | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Climate Zone x WBGT (2-Stage Multi-Ed Cities) | Nordic / Cool Temperate | 2-stage city log-OR diff | -0.0002 | — | -0.0002 | 0.9967 | 1.0000 | — | — | 0.9967 | 0.9967 | — | exact permutation (unchanged) | — | — | 1.0000 | 1.0000 | primary (16 tests) |
| Climate Zone x WBGT (2-Stage Multi-Ed Cities) | Tropical / Hot Arid | 2-stage city log-OR diff | 0.1129 | — | 0.1129 | 0.1429 | 1.0000 | — | — | 0.1429 | 0.1429 | — | exact permutation (unchanged) | — | — | 1.0000 | 1.0000 | primary (16 tests) |

## T4 FE vs clogit

| quantity | value | note | ci_low | ci_high |
|---|---|---|---|---|
| Clogit OR/degC, published 20,000-group sample (statsmodels refit) | 1.1138 | 66,658 rows | — | — |
| Clogit OR/degC, same sample, vectorised exact clogit | 1.1138 | city sandwich SE(logOR) 0.0044, G=29 | 1.1037 | 1.1239 |
| Clogit OR/degC, ALL discordant groups | 1.1138 | 171,816 groups, 576,217 rows; city sandwich t(28) | 1.1042 | 1.1235 |
| Clogit OR/degC, ALL discordant groups, excluding halted editions | 1.1074 | 167,580 groups | 1.0945 | 1.1204 |
| LPM within-runner slope, all same-city rows (pp/degC) | 1.5521 | nan | — | — |
| LPM within-runner slope, discordant groups only (pp/degC) | 3.0420 | nan | — | — |
| Discordant share of residual within-group exposure variance | 0.5101 | discordant rows 42.035% of same-city rows | — | — |
| Identity check: b_disc(FWL) x share (pp/degC) | 1.5521 | b_disc(FWL)=3.0429; equals the all-row slope exactly | — | — |
| Clogit-implied AME, discordant rows (pp/degC) | 2.2262 | alpha_g solved per group given beta; known small-T plug-in bias | — | — |
| Clogit-implied AME, all same-city rows (pp/degC; concordant = 0) | 0.9358 | nan | — | — |
| OR implied by +1.5521 pp at 24.65% baseline | 1.0853 | nan | — | — |
| pp implied by OR 1.1138 at 24.65% baseline | 2.0560 | nan | — | — |
| log-OR ratio clogit / LPM-implied | 1.3163 | nan | — | — |

## T5 DNF tipping point

| cohort | dnf_model | q_model | selection | slope_mean | slope_min | slope_max | ratio_to_finisher_only | imputed_rows | nominal_mean_dnf_rate_pct | realised_dnf_share_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| all | none (finishers only) | - | - | 1.5521 | 1.5521 | 1.5521 | 1.0000 | 0 | 0.0000 | 0.0000 |
| all | flat 2% | q=0 (no non-finisher strained) | uniform in city pool | 1.5136 | 1.5131 | 1.5146 | 0.9752 | 40932 | 2.0000 | 2.0000 |
| all | flat 2% | q=finisher rate (MAR within edition) | uniform in city pool | 1.5510 | 1.5505 | 1.5518 | 0.9993 | 40932 | 2.0000 | 2.0000 |
| all | flat 2% | q=2 x finisher rate | uniform in city pool | 1.5840 | 1.5833 | 1.5846 | 1.0205 | 40932 | 2.0000 | 2.0000 |
| all | flat 2% | q=1 (all strained) | uniform in city pool | 1.5242 | 1.5234 | 1.5262 | 0.9820 | 40932 | 2.0000 | 2.0000 |
| all | flat 2% | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.2777 | 1.2746 | 1.2796 | 0.8232 | 40932 | 2.0000 | 2.0000 |
| all | flat 5% | q=0 (no non-finisher strained) | uniform in city pool | 1.4590 | 1.4542 | 1.4629 | 0.9400 | 105554 | 5.0000 | 4.9997 |
| all | flat 5% | q=finisher rate (MAR within edition) | uniform in city pool | 1.5504 | 1.5463 | 1.5535 | 0.9989 | 105554 | 5.0000 | 4.9997 |
| all | flat 5% | q=2 x finisher rate | uniform in city pool | 1.6309 | 1.6276 | 1.6333 | 1.0507 | 105554 | 5.0000 | 4.9997 |
| all | flat 5% | q=1 (all strained) | uniform in city pool | 1.4833 | 1.4797 | 1.4874 | 0.9557 | 105554 | 5.0000 | 4.9997 |
| all | flat 5% | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 0.8786 | 0.8729 | 0.8839 | 0.5660 | 105554 | 5.0000 | 4.9997 |
| all | 2% at 12 degC, +0.25 pp/degC | q=0 (no non-finisher strained) | uniform in city pool | 1.4365 | 1.4355 | 1.4378 | 0.9255 | 54350 | 2.6276 | 2.6384 |
| all | 2% at 12 degC, +0.25 pp/degC | q=finisher rate (MAR within edition) | uniform in city pool | 1.5611 | 1.5600 | 1.5625 | 1.0058 | 54350 | 2.6276 | 2.6384 |
| all | 2% at 12 degC, +0.25 pp/degC | q=2 x finisher rate | uniform in city pool | 1.6737 | 1.6726 | 1.6752 | 1.0783 | 54350 | 2.6276 | 2.6384 |
| all | 2% at 12 degC, +0.25 pp/degC | q=1 (all strained) | uniform in city pool | 1.7342 | 1.7309 | 1.7360 | 1.1173 | 54350 | 2.6276 | 2.6384 |
| all | 2% at 12 degC, +0.25 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.2646 | 1.2631 | 1.2668 | 0.8148 | 54350 | 2.6276 | 2.6384 |
| all | 2% at 12 degC, +0.5 pp/degC | q=0 (no non-finisher strained) | uniform in city pool | 1.3645 | 1.3624 | 1.3678 | 0.8791 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | q=0 (no non-finisher strained) | slower-tilted (exp(0.5 z_pace)) | 1.3746 | 1.3735 | 1.3761 | 0.8856 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | q=finisher rate (MAR within edition) | uniform in city pool | 1.5687 | 1.5655 | 1.5720 | 1.0106 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | q=finisher rate (MAR within edition) | slower-tilted (exp(0.5 z_pace)) | 1.5596 | 1.5584 | 1.5610 | 1.0048 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | q=2 x finisher rate | uniform in city pool | 1.7529 | 1.7492 | 1.7561 | 1.1294 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | q=2 x finisher rate | slower-tilted (exp(0.5 z_pace)) | 1.7253 | 1.7238 | 1.7267 | 1.1115 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | q=1 (all strained) | uniform in city pool | 1.9021 | 1.8966 | 1.9054 | 1.2255 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | q=1 (all strained) | slower-tilted (exp(0.5 z_pace)) | 1.8433 | 1.8407 | 1.8472 | 1.1876 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.2079 | 1.2049 | 1.2129 | 0.7782 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +0.5 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | slower-tilted (exp(0.5 z_pace)) | 1.1910 | 1.1895 | 1.1942 | 0.7673 | 70032 | 3.3355 | 3.3739 |
| all | 2% at 12 degC, +1.0 pp/degC | q=0 (no non-finisher strained) | uniform in city pool | 1.2252 | 1.2220 | 1.2276 | 0.7894 | 105791 | 4.8745 | 5.0104 |
| all | 2% at 12 degC, +1.0 pp/degC | q=finisher rate (MAR within edition) | uniform in city pool | 1.5797 | 1.5774 | 1.5822 | 1.0177 | 105791 | 4.8745 | 5.0104 |
| all | 2% at 12 degC, +1.0 pp/degC | q=2 x finisher rate | uniform in city pool | 1.8984 | 1.8970 | 1.9008 | 1.2231 | 105791 | 4.8745 | 5.0104 |
| all | 2% at 12 degC, +1.0 pp/degC | q=1 (all strained) | uniform in city pool | 2.1970 | 2.1953 | 2.1987 | 1.4154 | 105791 | 4.8745 | 5.0104 |
| all | 2% at 12 degC, +1.0 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.0560 | 1.0535 | 1.0585 | 0.6804 | 105791 | 4.8745 | 5.0104 |
| all | strict-DNF calibrated | q=0 (no non-finisher strained) | uniform in city pool | 1.3617 | 1.3603 | 1.3630 | 0.8773 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | q=0 (no non-finisher strained) | slower-tilted (exp(0.5 z_pace)) | 1.3720 | 1.3712 | 1.3734 | 0.8839 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | q=finisher rate (MAR within edition) | uniform in city pool | 1.5687 | 1.5675 | 1.5700 | 1.0107 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | q=finisher rate (MAR within edition) | slower-tilted (exp(0.5 z_pace)) | 1.5603 | 1.5595 | 1.5617 | 1.0052 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | q=2 x finisher rate | uniform in city pool | 1.7557 | 1.7546 | 1.7573 | 1.1312 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | q=2 x finisher rate | slower-tilted (exp(0.5 z_pace)) | 1.7290 | 1.7278 | 1.7304 | 1.1140 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | q=1 (all strained) | uniform in city pool | 1.9172 | 1.9153 | 1.9198 | 1.2352 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | q=1 (all strained) | slower-tilted (exp(0.5 z_pace)) | 1.8600 | 1.8575 | 1.8634 | 1.1984 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.2261 | 1.2227 | 1.2282 | 0.7900 | 67672 | 3.2236 | 3.2639 |
| all | strict-DNF calibrated | adversarial: q=1 if cooler than city mean, else 0 | slower-tilted (exp(0.5 z_pace)) | 1.2111 | 1.2097 | 1.2140 | 0.7803 | 67672 | 3.2236 | 3.2639 |
| all | flat 5% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 0.8779 | 0.8746 | 0.8834 | 0.5656 | 105554 | 5.0000 | 4.9997 |
| all | flat 10% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 0.2400 | 0.2367 | 0.2422 | 0.1546 | 222848 | 10.00 | 9.9999 |
| all | flat 15% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -0.3738 | -0.3782 | -0.3702 | -0.2408 | 353943 | 15.00 | 15.00 |
| all | flat 20% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -0.9652 | -0.9673 | -0.9619 | -0.6218 | 501196 | 20.00 | 19.99 |
| all | flat 25% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -1.5473 | -1.5494 | -1.5450 | -0.9969 | 667682 | 25.00 | 24.98 |
| all | flat 30% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -2.1119 | -2.1183 | -2.1051 | -1.3606 | 857885 | 30.00 | 29.96 |
| all | flat 40% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -3.2276 | -3.2285 | -3.2264 | -2.0795 | 1332328 | 40.00 | 39.91 |
| all | flat 50% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -4.3433 | -4.3468 | -4.3404 | -2.7983 | 1993660 | 50.00 | 49.85 |
| all | 2% at 12 degC, +1 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 1.2287 | 1.2258 | 1.2305 | 0.7916 | 105791 | 4.8745 | 5.0104 |
| all | 2% at 12 degC, +2 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 0.9499 | 0.9490 | 0.9504 | 0.6120 | 187142 | 8.0022 | 8.5344 |
| all | 2% at 12 degC, +3 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 0.6693 | 0.6669 | 0.6718 | 0.4312 | 283279 | 11.16 | 12.38 |
| all | 2% at 12 degC, +5 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 0.0902 | 0.0875 | 0.0917 | 0.0581 | 545344 | 17.50 | 21.38 |
| all | 2% at 12 degC, +8 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | -0.8242 | -0.8248 | -0.8237 | -0.5310 | 1486838 | 26.94 | 42.57 |
| excl. halted | none (finishers only) | - | - | 1.4143 | 1.4143 | 1.4143 | 1.0000 | 0 | 0.0000 | 0.0000 |
| excl. halted | flat 2% | q=0 (no non-finisher strained) | uniform in city pool | 1.3807 | 1.3797 | 1.3827 | 0.9762 | 40599 | 2.0000 | 2.0000 |
| excl. halted | flat 2% | q=finisher rate (MAR within edition) | uniform in city pool | 1.4166 | 1.4158 | 1.4185 | 1.0016 | 40599 | 2.0000 | 2.0000 |
| excl. halted | flat 2% | q=2 x finisher rate | uniform in city pool | 1.4525 | 1.4507 | 1.4543 | 1.0270 | 40599 | 2.0000 | 2.0000 |
| excl. halted | flat 2% | q=1 (all strained) | uniform in city pool | 1.3924 | 1.3886 | 1.3939 | 0.9845 | 40599 | 2.0000 | 2.0000 |
| excl. halted | flat 2% | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.1300 | 1.1267 | 1.1328 | 0.7990 | 40599 | 2.0000 | 2.0000 |
| excl. halted | flat 5% | q=0 (no non-finisher strained) | uniform in city pool | 1.3323 | 1.3290 | 1.3379 | 0.9420 | 104695 | 5.0000 | 4.9997 |
| excl. halted | flat 5% | q=finisher rate (MAR within edition) | uniform in city pool | 1.4196 | 1.4167 | 1.4237 | 1.0037 | 104695 | 5.0000 | 4.9997 |
| excl. halted | flat 5% | q=2 x finisher rate | uniform in city pool | 1.5068 | 1.5042 | 1.5095 | 1.0654 | 104695 | 5.0000 | 4.9997 |
| excl. halted | flat 5% | q=1 (all strained) | uniform in city pool | 1.3590 | 1.3559 | 1.3606 | 0.9609 | 104695 | 5.0000 | 4.9997 |
| excl. halted | flat 5% | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 0.7158 | 0.7132 | 0.7196 | 0.5061 | 104695 | 5.0000 | 4.9997 |
| excl. halted | 2% at 12 degC, +0.25 pp/degC | q=0 (no non-finisher strained) | uniform in city pool | 1.3053 | 1.3041 | 1.3087 | 0.9229 | 53601 | 2.6133 | 2.6237 |
| excl. halted | 2% at 12 degC, +0.25 pp/degC | q=finisher rate (MAR within edition) | uniform in city pool | 1.4230 | 1.4210 | 1.4270 | 1.0061 | 53601 | 2.6133 | 2.6237 |
| excl. halted | 2% at 12 degC, +0.25 pp/degC | q=2 x finisher rate | uniform in city pool | 1.5406 | 1.5378 | 1.5453 | 1.0893 | 53601 | 2.6133 | 2.6237 |
| excl. halted | 2% at 12 degC, +0.25 pp/degC | q=1 (all strained) | uniform in city pool | 1.6112 | 1.6059 | 1.6169 | 1.1392 | 53601 | 2.6133 | 2.6237 |
| excl. halted | 2% at 12 degC, +0.25 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.1212 | 1.1190 | 1.1265 | 0.7927 | 53601 | 2.6133 | 2.6237 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=0 (no non-finisher strained) | uniform in city pool | 1.2361 | 1.2352 | 1.2382 | 0.8740 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=0 (no non-finisher strained) | slower-tilted (exp(0.5 z_pace)) | 1.2475 | 1.2447 | 1.2514 | 0.8821 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=finisher rate (MAR within edition) | uniform in city pool | 1.4278 | 1.4272 | 1.4293 | 1.0095 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=finisher rate (MAR within edition) | slower-tilted (exp(0.5 z_pace)) | 1.4186 | 1.4160 | 1.4215 | 1.0030 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=2 x finisher rate | uniform in city pool | 1.6195 | 1.6186 | 1.6204 | 1.1451 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=2 x finisher rate | slower-tilted (exp(0.5 z_pace)) | 1.5897 | 1.5873 | 1.5915 | 1.1240 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=1 (all strained) | uniform in city pool | 1.7907 | 1.7884 | 1.7923 | 1.2661 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | q=1 (all strained) | slower-tilted (exp(0.5 z_pace)) | 1.7255 | 1.7237 | 1.7270 | 1.2200 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.0702 | 1.0695 | 1.0715 | 0.7566 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +0.5 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | slower-tilted (exp(0.5 z_pace)) | 1.0542 | 1.0516 | 1.0563 | 0.7453 | 68839 | 3.3075 | 3.3447 |
| excl. halted | 2% at 12 degC, +1.0 pp/degC | q=0 (no non-finisher strained) | uniform in city pool | 1.1036 | 1.0989 | 1.1067 | 0.7803 | 103615 | 4.8202 | 4.9507 |
| excl. halted | 2% at 12 degC, +1.0 pp/degC | q=finisher rate (MAR within edition) | uniform in city pool | 1.4326 | 1.4291 | 1.4357 | 1.0129 | 103615 | 4.8202 | 4.9507 |
| excl. halted | 2% at 12 degC, +1.0 pp/degC | q=2 x finisher rate | uniform in city pool | 1.7615 | 1.7587 | 1.7646 | 1.2454 | 103615 | 4.8202 | 4.9507 |
| excl. halted | 2% at 12 degC, +1.0 pp/degC | q=1 (all strained) | uniform in city pool | 2.0994 | 2.0968 | 2.1023 | 1.4843 | 103615 | 4.8202 | 4.9507 |
| excl. halted | 2% at 12 degC, +1.0 pp/degC | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 0.9249 | 0.9194 | 0.9286 | 0.6539 | 103615 | 4.8202 | 4.9507 |
| excl. halted | strict-DNF calibrated | q=0 (no non-finisher strained) | uniform in city pool | 1.2326 | 1.2304 | 1.2348 | 0.8715 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | q=0 (no non-finisher strained) | slower-tilted (exp(0.5 z_pace)) | 1.2448 | 1.2420 | 1.2486 | 0.8801 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | q=finisher rate (MAR within edition) | uniform in city pool | 1.4266 | 1.4242 | 1.4282 | 1.0087 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | q=finisher rate (MAR within edition) | slower-tilted (exp(0.5 z_pace)) | 1.4191 | 1.4166 | 1.4217 | 1.0033 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | q=2 x finisher rate | uniform in city pool | 1.6205 | 1.6179 | 1.6236 | 1.1458 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | q=2 x finisher rate | slower-tilted (exp(0.5 z_pace)) | 1.5933 | 1.5911 | 1.5950 | 1.1266 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | q=1 (all strained) | uniform in city pool | 1.8042 | 1.8014 | 1.8091 | 1.2756 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | q=1 (all strained) | slower-tilted (exp(0.5 z_pace)) | 1.7432 | 1.7417 | 1.7454 | 1.2325 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 1.0879 | 1.0855 | 1.0904 | 0.7692 | 66478 | 3.1947 | 3.2337 |
| excl. halted | strict-DNF calibrated | adversarial: q=1 if cooler than city mean, else 0 | slower-tilted (exp(0.5 z_pace)) | 1.0758 | 1.0731 | 1.0777 | 0.7607 | 66478 | 3.1947 | 3.2337 |
| excl. halted | flat 5% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 0.7119 | 0.7067 | 0.7158 | 0.5034 | 104695 | 5.0000 | 4.9997 |
| excl. halted | flat 10% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | 0.0565 | 0.0539 | 0.0584 | 0.0400 | 221035 | 10.00 | 9.9999 |
| excl. halted | flat 15% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -0.5757 | -0.5776 | -0.5737 | -0.4071 | 351063 | 15.00 | 15.00 |
| excl. halted | flat 20% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -1.1830 | -1.1880 | -1.1797 | -0.8364 | 497116 | 20.00 | 19.99 |
| excl. halted | flat 25% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -1.7641 | -1.7645 | -1.7638 | -1.2473 | 662243 | 25.00 | 24.98 |
| excl. halted | flat 30% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -2.3411 | -2.3431 | -2.3376 | -1.6553 | 850892 | 30.00 | 29.96 |
| excl. halted | flat 40% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -3.4682 | -3.4709 | -3.4663 | -2.4521 | 1321449 | 40.00 | 39.91 |
| excl. halted | flat 50% (tipping search i) | adversarial: q=1 if cooler than city mean, else 0 | uniform in city pool | -4.5941 | -4.5965 | -4.5928 | -3.2482 | 1977342 | 50.00 | 49.85 |
| excl. halted | 2% at 12 degC, +1 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 1.1062 | 1.1027 | 1.1097 | 0.7821 | 103615 | 4.8202 | 4.9507 |
| excl. halted | 2% at 12 degC, +2 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 0.8481 | 0.8467 | 0.8497 | 0.5996 | 182489 | 7.8957 | 8.4026 |
| excl. halted | 2% at 12 degC, +3 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 0.5887 | 0.5857 | 0.5923 | 0.4163 | 275086 | 11.00 | 12.15 |
| excl. halted | 2% at 12 degC, +5 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | 0.0720 | 0.0692 | 0.0751 | 0.0509 | 521408 | 17.24 | 20.77 |
| excl. halted | 2% at 12 degC, +8 pp/degC (tipping search ii) | q=0 (no non-finisher strained) | uniform in city pool | -0.7549 | -0.7578 | -0.7521 | -0.5338 | 1338422 | 26.60 | 40.22 |

## T6 heat-cold calendar (28 lowland cities, equal weight)

| scenario | shift_weeks | heat_p21 | cold_t4 | cold_t2 | cold_t0 | cold_wbgt5 | union_heat_or_t4 | peak_wbgt_mean |
|---|---|---|---|---|---|---|---|---|
| Historical 1995-2014 | 0 | 5.1539 | 7.8818 | 3.0419 | 1.1022 | 2.0197 | 13.04 | 14.92 |
| Historical 1995-2014 | 1 | 3.0850 | 11.22 | 4.7660 | 1.7118 | 3.8424 | 14.30 | 14.00 |
| Historical 1995-2014 | 2 | 1.4347 | 15.48 | 7.2319 | 2.8009 | 6.3272 | 16.91 | 13.04 |
| Historical 1995-2014 | 3 | 0.7143 | 20.28 | 10.54 | 4.4324 | 9.9721 | 20.99 | 12.06 |
| Historical 1995-2014 | 4 | 0.3140 | 24.72 | 13.73 | 6.2982 | 14.48 | 25.03 | 11.14 |
| Historical 1995-2014 | 5 | 0.1964 | 30.15 | 17.92 | 8.8597 | 19.91 | 30.35 | 10.23 |
| Historical 1995-2014 | 6 | 0.1287 | 36.40 | 22.72 | 12.01 | 26.53 | 36.53 | 9.3054 |
| Historical 1995-2014 | 7 | 0.1285 | 42.05 | 27.72 | 15.63 | 32.87 | 42.17 | 8.4618 |
| Historical 1995-2014 | 8 | 0.1345 | 47.73 | 32.93 | 19.74 | 39.12 | 47.87 | 7.6926 |
| SSP2-4.5 2041-2060 | 0 | 10.07 | 4.5554 | 1.6170 | 0.5099 | 1.0283 | 14.63 | 16.04 |
| SSP2-4.5 2041-2060 | 1 | 6.6958 | 6.8842 | 2.5296 | 0.7759 | 2.0012 | 13.58 | 15.14 |
| SSP2-4.5 2041-2060 | 2 | 3.9520 | 9.8760 | 3.9899 | 1.2618 | 3.4873 | 13.83 | 14.20 |
| SSP2-4.5 2041-2060 | 3 | 2.2069 | 13.56 | 6.0768 | 1.9969 | 5.9056 | 15.77 | 13.23 |
| SSP2-4.5 2041-2060 | 4 | 1.2709 | 17.14 | 8.3218 | 3.0770 | 9.1089 | 18.41 | 12.34 |
| SSP2-4.5 2041-2060 | 5 | 0.8308 | 21.49 | 11.26 | 4.6873 | 13.35 | 22.32 | 11.46 |
| SSP2-4.5 2041-2060 | 6 | 0.5182 | 26.62 | 14.90 | 6.7445 | 18.61 | 27.14 | 10.55 |
| SSP2-4.5 2041-2060 | 7 | 0.4687 | 31.76 | 18.89 | 9.3991 | 24.25 | 32.23 | 9.7282 |
| SSP2-4.5 2041-2060 | 8 | 0.4649 | 36.98 | 23.18 | 12.52 | 29.90 | 37.44 | 8.9732 |
| SSP5-8.5 2041-2060 | 0 | 11.82 | 4.0062 | 1.3707 | 0.4409 | 0.8473 | 15.82 | 16.37 |
| SSP5-8.5 2041-2060 | 1 | 8.0246 | 6.0554 | 2.1441 | 0.6404 | 1.6379 | 14.08 | 15.45 |
| SSP5-8.5 2041-2060 | 2 | 4.9212 | 8.7056 | 3.4064 | 1.0205 | 2.9371 | 13.63 | 14.51 |
| SSP5-8.5 2041-2060 | 3 | 2.8202 | 12.05 | 5.1621 | 1.5278 | 5.0734 | 14.87 | 13.53 |
| SSP5-8.5 2041-2060 | 4 | 1.6589 | 15.34 | 7.1485 | 2.4023 | 8.0427 | 17.00 | 12.64 |
| SSP5-8.5 2041-2060 | 5 | 1.0783 | 19.48 | 9.7650 | 3.7900 | 11.98 | 20.56 | 11.76 |
| SSP5-8.5 2041-2060 | 6 | 0.6610 | 24.37 | 13.11 | 5.5579 | 16.91 | 25.03 | 10.86 |
| SSP5-8.5 2041-2060 | 7 | 0.5771 | 29.33 | 16.85 | 7.9263 | 22.30 | 29.90 | 10.04 |
| SSP5-8.5 2041-2060 | 8 | 0.5609 | 34.34 | 20.89 | 10.73 | 27.61 | 34.90 | 9.2987 |

## T7 natural experiment

| analysis | term | estimate | n | G | se_cr1 | p_webb_H0_0 | p_rademacher_H0_0 | p_webb_H0_1 | p_rademacher_H0_1 | ci_webb_low | ci_webb_high | model_projected_per_hour |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A. edition WLS, city FE [all editions]: observed ~ pred_ref + d_pred | d_pred | -1.5277 | 94 | 9 | 0.8767 | 0.4304 | 0.4453 | 0.3559 | 0.3906 | -7.7400 | 4.8752 | — |
| A. edition WLS, city FE [all editions]: observed ~ pred_ref + d_pred | pred_ref | 1.1107 | 94 | 9 | 0.1910 | 0.0136 | 0.0156 | 0.7109 | 0.7109 | 0.5163 | 2.1221 | — |
| A2. + year trend [all editions] | d_pred | -1.8426 | 94 | 9 | 0.7770 | 0.2503 | 0.2852 | 0.1957 | 0.2461 | -6.6574 | 3.6057 | — |
| B. edition WLS, city FE [all editions]: observed per hour later start | shift_h | 7.9459 | 94 | 9 | 2.2442 | 0.0474 | 0.0664 | — | — | 0.0945 | 13.00 | 0.7178 |
| B. difference observed - model-projected per hour [all editions] | shift_h | 7.2282 | 94 | 9 | 2.5688 | 0.1097 | 0.1172 | — | — | -2.2500 | 12.61 | — |
| A. edition WLS, city FE [excl. halted]: observed ~ pred_ref + d_pred | d_pred | -1.3382 | 92 | 9 | 0.7527 | 0.4165 | 0.4375 | 0.3333 | 0.3867 | -4.2657 | 5.1780 | — |
| A. edition WLS, city FE [excl. halted]: observed ~ pred_ref + d_pred | pred_ref | 0.9694 | 92 | 9 | 0.1335 | 0.0056 | 0.0156 | 0.8126 | 0.8086 | 0.5196 | 1.6878 | — |
| A2. + year trend [excl. halted] | d_pred | -1.6110 | 92 | 9 | 0.7036 | 0.2637 | 0.2969 | 0.1909 | 0.2305 | -4.6468 | 4.2678 | — |
| B. edition WLS, city FE [excl. halted]: observed per hour later start | shift_h | 5.7688 | 92 | 9 | 1.6709 | 0.0554 | 0.0625 | — | — | -0.1991 | 8.4689 | 0.7561 |
| B. difference observed - model-projected per hour [excl. halted] | shift_h | 5.0127 | 92 | 9 | 2.0703 | 0.1265 | 0.1367 | — | — | -2.4491 | 8.3283 | — |
| C. within-runner (runner x city FE) [all], 271,772 groups | d_pred | -0.0122 | 772448 | 9 | 0.5871 | 0.9857 | 0.9844 | 0.2327 | 0.2383 | -1.3536 | 2.7391 | — |
| C. within-runner (runner x city FE) [excl. halted], 265,312 groups | d_pred | 0.1624 | 751491 | 9 | 0.5418 | 0.7731 | 0.8047 | 0.2980 | 0.2695 | -1.5174 | 2.5738 | — |
