# News Ripples - all findings

Exported 2026-11-27 from results/results.json. Event modes: shock, sentiment (primary: shock). Training 2021-01-01 to 2022-12-31, test 2023. Null repetitions 1000, FDR q < 0.05, min events per pair 5.

## 1. Data and coverage

| Item | Value |
|---|---|
| Companies | 183 selected, 147 with 2021–2023 prices |
| Companies without 2021-2023 prices | AMCR, AXON, BAC, BALL, CDW, CSCO, EXPD, FCX, FRC, GD, HII, HON, HWM, IEX, IFF, INTU, IP, IR, IT, ITW, KEYS, MAS, MCHP, MLM, MMM, NXPI, PPG, PTC, RTX, SBNY, SHW, SMCI, SNA, SNPS, TEL, UAL |
| Headlines used (2021-2023) | 133,649 |
| Headlines per year | 2021: 21,634, 2022: 43,761, 2023: 68,254 |
| Companies with >= 20 news days | 136 |
| Companies with no headlines | 35 (AMCR, AXON, BAC, BALL, CDW, CSCO, EXPD, FCX, FRC, GD, HII, HON, HWM, IEX, IFF, INTU, IP, IR, IT, ITW, J, JBHT, JBL, JCI, JPM, KEYS, MAS, MCHP, NXPI, PACW, PPG, PTC, RTX, SNPS, TEL) |
| Companies with < 20 headlines in 2021-2022 | 51 |
| Companies missing price files | P, FDXF, FERG, GEV, HONA, PLTR, Q, SNDK, STX, SW, STLD, TDY, TXT, TDG, VLTO, WM, SIVB |
| Timestamps that are date only | 99.8% |
| Sentences naming >= 2 companies | 46,886 |
| Trading days | 752 |
| Median daily abnormal-return sd | 1.56% |
| Sentiment method | FinBERT (ProsusAI/finbert) |
| Headline sentiment classes | neutral 62%, positive 22%, negative 16% |
| LLM relation extraction | not run: relations read from relations_new_updated.csv (hand-labelled) (0 calls, 2262 candidate sentences) |

## 2. News events

|  | Shock events | Sentiment events |
|---|---|---|
| Events | 2,089 | 5,542 |
| Positive | 1,070 | 3,715 |
| Negative | 1,019 | 1,827 |
| Events per company (median) | 15 | 42 |
| Companies with events | 130 | 137 |

Event types (shock): other 1021, earnings 846, merger 110, guidance 53, contract_order 17, product_launch 16, policy 14, legal 12

Event types (sentiment): other 3710, earnings 1356, merger 154, contract_order 137, guidance 77, legal 50, product_launch 39, policy 19

FinBERT sign matches the shock-day return on 71.2% of 1,253 shock days with an opinion (coin flip 50%). Events in both modes: 391.

Validation: hand labels not filled in; FinBERT vs lexicon agreement 67.0% (chance 51.2%)

## 3. Q1 - Reaction network (learned on 2021-2022)

|  | Shock events | Sentiment events |
|---|---|---|
| Training events | 1,283 | 3,653 |
| Pairs tested | 16,341 | 19,067 |
| Pairs with p < 0.05 (real days) | 2,234 | 1,444 |
| Share p < 0.05 real vs placebo | 13.7% vs 4.6% | 7.6% vs 5.6% |
| Pairs with p < 0.05 (placebo days) | 758 | 1,072 |
| Links after FDR (real) | 353 | 18 |
| Links after FDR (placebo) | 0 | 0 |
| Links moving with | 216 | 11 |
| Links moving against | 137 | 7 |
| Same-sector share of links | 54.1% | 33.3% |
| Same-sector share of tested pairs | 34.9% | 34.3% |
| Own move in event direction (day 0+1) | +5.85% | +0.46% |
| Companies with >= 1 link | 139 | 29 |

### Top influencers and followers (shock)

| Rank | Influencer | out-links | Follower | in-links |
|---|---|---|---|---|
| 1 | PNC | 14 | FITB | 9 |
| 2 | CAT | 19 | KEY | 9 |
| 3 | NVDA | 19 | MTB | 8 |
| 4 | CPRT | 12 | HBAN | 9 |
| 5 | ETN | 13 | WDAY | 7 |
| 6 | AMAT | 12 | LMT | 5 |
| 7 | NOC | 9 | LDOS | 7 |
| 8 | NOW | 11 | TER | 6 |

Known pairs tested (shock): NVDA->AMD +2.53% (p=3.88e-05); AMD->NVDA +1.43% (p=0.0213); AAPL->QCOM +1.53% (p=0.0403); AAPL->AVGO +0.80% (p=0.243); AAPL->SWKS +1.03% (p=0.144); AAPL->TXN +0.46% (p=0.36); AAPL->GLW -0.22% (p=0.687)

### Top influencers and followers (sentiment)

| Rank | Influencer | out-links | Follower | in-links |
|---|---|---|---|---|
| 1 | PWR | 2 | GLW | 4 |
| 2 | VMC | 1 | DDOG | 1 |
| 3 | ROP | 2 | FSLR | 1 |
| 4 | WAB | 1 | WFC | 1 |
| 5 | DOW | 1 | FICO | 1 |
| 6 | COHR | 1 | CFG | 1 |
| 7 | AVY | 1 | ROP | 1 |
| 8 | PH | 1 | KEY | 1 |

Known pairs tested (sentiment): NVDA->AMD +1.89% (p=0.00131); AMD->NVDA -0.51% (p=0.293); AAPL->AVGO +0.16% (p=0.754)

## 4. Q2 - Does the news text reveal the links?

| Mode | Text network | Text links | Overlap | Null mean | Null sd | z | p (empirical) |
|---|---|---|---|---|---|---|---|
| Shock events | comention | 1,758 | 134 | 78.7 | 5.9 | 9.41 | 0.0020 |
| Sentiment events | comention | 1,758 | 0 | 1.6 | 1.1 | -1.42 | 1.0000 |

### Pooled reaction by pair type (excess 2-day move in the event direction, 95% CI over source companies)

| Pair type | Shock events | Sentiment events | placebo (shock) | placebo (sentiment) | pairs |
|---|---|---|---|---|---|
| same sub-industry | +0.80% [+0.64%, +0.96%] | +0.08% [+0.00%, +0.15%] | -0.04% | -0.01% | 551 |
| same sector, other sub-industry | +0.12% [+0.06%, +0.17%] | +0.01% [-0.02%, +0.04%] | +0.00% | -0.02% | 5,158 |
| different sector | -0.15% [-0.18%, -0.12%] | -0.02% [-0.04%, -0.00%] | +0.00% | +0.01% | 10,632 |
| linked in news text | +0.18% [+0.12%, +0.24%] | -0.00% [-0.03%, +0.03%] | +0.01% | -0.01% | 2,913 |
| not linked in news text | -0.08% [-0.10%, -0.07%] | -0.01% [-0.02%, -0.00%] | -0.00% | +0.01% | 13,428 |
| text-linked, different sector | -0.19% [-0.27%, -0.12%] | -0.04% [-0.08%, +0.00%] | +0.03% | +0.01% | 1,234 |
| text-linked, same sub-industry | +0.96% [+0.77%, +1.13%] | +0.13% [+0.04%, +0.22%] | -0.02% | -0.06% | 365 |
| not text-linked, same sub-industry | +0.49% [+0.28%, +0.70%] | -0.02% [-0.12%, +0.07%] | -0.08% | +0.08% | 186 |
| not text-linked, different sector | -0.15% [-0.18%, -0.12%] | -0.02% [-0.04%, -0.00%] | -0.00% | +0.01% | 9,398 |
| text minus not text | +0.26% [+0.19%, +0.33%] | +0.01% [-0.02%, +0.04%] | +0.02% | -0.02% | n/a |
| same sub-industry minus different sector | +0.96% [+0.78%, +1.13%] | +0.10% [+0.01%, +0.18%] | -0.04% | -0.02% | n/a |
| text minus not text, within same sub-industry | +0.47% [+0.22%, +0.70%] | +0.15% [+0.04%, +0.28%] | +0.06% | -0.14% | n/a |
| text minus not text, within different sectors | -0.04% [-0.11%, +0.03%] | -0.02% [-0.07%, +0.02%] | +0.03% | +0.00% | n/a |

### Q2 by relation type, Shock events (main, confidence >= 0.7); links: supplier/customer 90, competitor 57, partner 69

| Stratum | Pair type | Pairs | Sources | Excess [95% CI] | Placebo | Minus unlinked [95% CI] | Too small |
|---|---|---|---|---|---|---|---|
| same sub-industry | supplier/customer | 19 | 16 | +1.07% [+0.44%, +1.91%] | -0.07% | +0.64% [-0.04%, +1.51%] | yes (< 20) |
| same sub-industry | customer news → supplier | 8 | 7 | +0.92% [+0.28%, +1.67%] | -0.09% | +0.49% [-0.16%, +1.27%] | yes (< 20) |
| same sub-industry | supplier news → customer | 11 | 9 | +1.18% [+0.15%, +2.61%] | -0.06% | +0.75% [-0.26%, +2.19%] | yes (< 20) |
| same sub-industry | competitor | 45 | 28 | +0.91% [+0.54%, +1.25%] | -0.03% | +0.47% [+0.06%, +0.84%] |  |
| same sub-industry | partner | 17 | 13 | +1.26% [+0.59%, +1.83%] | +0.16% | +0.82% [+0.15%, +1.45%] | yes (< 20) |
| same sub-industry | co-mentioned only | 307 | 93 | +0.95% [+0.76%, +1.13%] | -0.01% | +0.52% [+0.28%, +0.74%] |  |
| same sub-industry | unlinked | 176 | 75 | +0.43% [+0.23%, +0.64%] | -0.08% | reference |  |
| different sector | supplier/customer | 20 | 17 | -0.14% [-0.66%, +0.35%] | +0.27% | +0.01% [-0.51%, +0.50%] |  |
| different sector | customer news → supplier | 8 | 7 | -0.00% [-0.84%, +0.66%] | +0.36% | +0.15% [-0.69%, +0.81%] | yes (< 20) |
| different sector | supplier news → customer | 12 | 10 | -0.23% [-0.89%, +0.47%] | +0.21% | -0.08% [-0.75%, +0.62%] | yes (< 20) |
| different sector | competitor | 0 | 0 | n/a | n/a | n/a | yes (< 20) |
| different sector | partner | 13 | 10 | -0.26% [-1.08%, +0.27%] | +0.51% | -0.11% [-0.95%, +0.42%] | yes (< 20) |
| different sector | co-mentioned only | 1,218 | 109 | -0.19% [-0.27%, -0.12%] | +0.02% | -0.04% [-0.11%, +0.03%] |  |
| different sector | unlinked | 9,381 | 114 | -0.15% [-0.18%, -0.12%] | -0.00% | reference |  |

### Q2 by relation type, Sentiment events (main, confidence >= 0.7); links: supplier/customer 90, competitor 57, partner 69

| Stratum | Pair type | Pairs | Sources | Excess [95% CI] | Placebo | Minus unlinked [95% CI] | Too small |
|---|---|---|---|---|---|---|---|
| same sub-industry | supplier/customer | 19 | 16 | -0.05% [-0.42%, +0.25%] | -0.19% | -0.03% [-0.40%, +0.28%] | yes (< 20) |
| same sub-industry | customer news → supplier | 8 | 7 | -0.14% [-0.89%, +0.48%] | -0.06% | -0.12% [-0.87%, +0.50%] | yes (< 20) |
| same sub-industry | supplier news → customer | 11 | 9 | +0.02% [-0.36%, +0.29%] | -0.28% | +0.04% [-0.34%, +0.34%] | yes (< 20) |
| same sub-industry | competitor | 46 | 30 | +0.18% [+0.01%, +0.34%] | -0.14% | +0.20% [+0.01%, +0.38%] |  |
| same sub-industry | partner | 18 | 14 | +0.17% [-0.06%, +0.41%] | -0.14% | +0.19% [-0.05%, +0.44%] | yes (< 20) |
| same sub-industry | co-mentioned only | 349 | 106 | +0.14% [+0.03%, +0.23%] | -0.03% | +0.16% [+0.05%, +0.29%] |  |
| same sub-industry | unlinked | 231 | 89 | -0.02% [-0.12%, +0.07%] | +0.09% | reference |  |
| different sector | supplier/customer | 19 | 17 | +0.18% [-0.01%, +0.40%] | +0.36% | +0.20% [+0.01%, +0.43%] | yes (< 20) |
| different sector | customer news → supplier | 6 | 6 | +0.23% [-0.02%, +0.46%] | +0.77% | +0.25% [-0.00%, +0.48%] | yes (< 20) |
| different sector | supplier news → customer | 13 | 11 | +0.16% [-0.12%, +0.49%] | +0.10% | +0.18% [-0.10%, +0.51%] | yes (< 20) |
| different sector | competitor | 0 | 0 | n/a | n/a | n/a | yes (< 20) |
| different sector | partner | 14 | 11 | -0.34% [-0.93%, +0.11%] | -0.02% | -0.32% [-0.91%, +0.13%] | yes (< 20) |
| different sector | co-mentioned only | 1,364 | 124 | -0.04% [-0.08%, +0.00%] | +0.01% | -0.02% [-0.06%, +0.03%] |  |
| different sector | unlinked | 11,127 | 131 | -0.02% [-0.04%, -0.00%] | +0.01% | reference |  |

### Q2 by relation type, Shock events (robustness, all confidences); links: supplier/customer 93, competitor 58, partner 70

| Stratum | Pair type | Pairs | Sources | Excess [95% CI] | Placebo | Minus unlinked [95% CI] | Too small |
|---|---|---|---|---|---|---|---|
| same sub-industry | supplier/customer | 20 | 16 | +1.01% [+0.38%, +1.88%] | -0.07% | +0.57% [-0.11%, +1.48%] |  |
| same sub-industry | customer news → supplier | 8 | 7 | +0.92% [+0.28%, +1.67%] | -0.09% | +0.49% [-0.17%, +1.27%] | yes (< 20) |
| same sub-industry | supplier news → customer | 12 | 9 | +1.07% [+0.10%, +2.60%] | -0.06% | +0.63% [-0.33%, +2.19%] | yes (< 20) |
| same sub-industry | competitor | 45 | 28 | +0.91% [+0.54%, +1.25%] | -0.03% | +0.47% [+0.05%, +0.84%] |  |
| same sub-industry | partner | 19 | 15 | +1.18% [+0.59%, +1.74%] | +0.10% | +0.75% [+0.13%, +1.31%] | yes (< 20) |
| same sub-industry | co-mentioned only | 305 | 92 | +0.96% [+0.76%, +1.14%] | -0.01% | +0.52% [+0.27%, +0.75%] |  |
| same sub-industry | unlinked | 175 | 74 | +0.44% [+0.24%, +0.64%] | -0.08% | reference |  |
| different sector | supplier/customer | 20 | 17 | -0.14% [-0.66%, +0.35%] | +0.27% | +0.01% [-0.51%, +0.50%] |  |
| different sector | customer news → supplier | 8 | 7 | -0.00% [-0.84%, +0.66%] | +0.36% | +0.15% [-0.69%, +0.81%] | yes (< 20) |
| different sector | supplier news → customer | 12 | 10 | -0.23% [-0.89%, +0.47%] | +0.21% | -0.08% [-0.75%, +0.62%] | yes (< 20) |
| different sector | competitor | 0 | 0 | n/a | n/a | n/a | yes (< 20) |
| different sector | partner | 13 | 10 | -0.26% [-1.08%, +0.27%] | +0.51% | -0.11% [-0.95%, +0.42%] | yes (< 20) |
| different sector | co-mentioned only | 1,218 | 109 | -0.19% [-0.27%, -0.12%] | +0.02% | -0.04% [-0.11%, +0.03%] |  |
| different sector | unlinked | 9,381 | 114 | -0.15% [-0.18%, -0.12%] | -0.00% | reference |  |

### Q2 by relation type, Sentiment events (robustness, all confidences); links: supplier/customer 93, competitor 58, partner 70

| Stratum | Pair type | Pairs | Sources | Excess [95% CI] | Placebo | Minus unlinked [95% CI] | Too small |
|---|---|---|---|---|---|---|---|
| same sub-industry | supplier/customer | 20 | 16 | -0.06% [-0.42%, +0.21%] | -0.16% | -0.04% [-0.40%, +0.24%] |  |
| same sub-industry | customer news → supplier | 8 | 7 | -0.14% [-0.89%, +0.48%] | -0.06% | -0.12% [-0.87%, +0.50%] | yes (< 20) |
| same sub-industry | supplier news → customer | 12 | 9 | -0.01% [-0.36%, +0.22%] | -0.23% | +0.01% [-0.34%, +0.27%] | yes (< 20) |
| same sub-industry | competitor | 46 | 30 | +0.18% [+0.01%, +0.34%] | -0.14% | +0.20% [+0.00%, +0.38%] |  |
| same sub-industry | partner | 20 | 15 | +0.14% [-0.08%, +0.37%] | -0.17% | +0.16% [-0.06%, +0.39%] |  |
| same sub-industry | co-mentioned only | 347 | 105 | +0.14% [+0.04%, +0.23%] | -0.03% | +0.16% [+0.05%, +0.29%] |  |
| same sub-industry | unlinked | 230 | 88 | -0.02% [-0.12%, +0.07%] | +0.09% | reference |  |
| different sector | supplier/customer | 19 | 17 | +0.18% [-0.01%, +0.40%] | +0.36% | +0.20% [+0.01%, +0.43%] | yes (< 20) |
| different sector | customer news → supplier | 6 | 6 | +0.23% [-0.02%, +0.46%] | +0.77% | +0.25% [-0.00%, +0.48%] | yes (< 20) |
| different sector | supplier news → customer | 13 | 11 | +0.16% [-0.12%, +0.49%] | +0.10% | +0.18% [-0.10%, +0.51%] | yes (< 20) |
| different sector | competitor | 0 | 0 | n/a | n/a | n/a | yes (< 20) |
| different sector | partner | 14 | 11 | -0.34% [-0.93%, +0.11%] | -0.02% | -0.32% [-0.91%, +0.13%] | yes (< 20) |
| different sector | co-mentioned only | 1,364 | 124 | -0.04% [-0.08%, +0.00%] | +0.01% | -0.02% [-0.06%, +0.03%] |  |
| different sector | unlinked | 11,127 | 131 | -0.02% [-0.04%, -0.00%] | +0.01% | reference |  |

## 5. Q3 - Hidden or obvious links?

|  | Shock events | Sentiment events |
|---|---|---|
| Cross-sector share of links | 45.9% | 66.7% |
| ... of all tested pairs (random) | 65.1% | 65.7% |
| ... positive links | 25.0% | 54.5% |
| ... negative links | 78.8% | 85.7% |
| Louvain communities | 12 | 8 |
| Modularity | 0.721 | 0.809 |
| NMI communities vs sectors | 0.359 | 0.328 |
| NMI communities vs sub-industries | 0.622 | 0.787 |
| NMI, shuffled labels (mean) | 0.087 | 0.298 |
| NMI, shuffled labels (95th pct) | 0.118 | 0.408 |

## 6. Q4 - Prediction on 2023 (links learned on 2021-2022)

### Shock events: 733 test events used (of 806); best baseline = price_correlation

| Method | Hit rate (day 0+1) | Group hit rate | Hit rate (day 1 only) | Mean signed return | Events | Companies/event |
|---|---|---|---|---|---|---|
| network | 60.0% [58.1%, 62.1%] | 64.3% [60.8%, 67.7%] | 49.6% [47.6%, 51.6%] | +0.61% [+0.49%, +0.73%] | 733 | 4.5 |
| network_fdr_only | 63.3% [60.1%, 66.5%] | 67.0% [62.7%, 71.3%] | 50.3% [46.7%, 53.8%] | +0.85% [+0.67%, +1.04%] | 512 | 2.6 |
| price_correlation | 65.6% [63.1%, 67.7%] | 69.7% [66.4%, 72.9%] | 49.5% [46.8%, 52.0%] | +1.06% [+0.91%, +1.21%] | 733 | 4.4 |
| random | 49.8% [47.7%, 51.9%] | 50.9% [47.3%, 54.3%] | 50.1% [48.1%, 52.0%] | -0.03% [-0.11%, +0.06%] | 733 | 3.8 |
| same_sector_random | 56.5% [54.4%, 58.6%] | 57.4% [53.9%, 60.7%] | 49.5% [47.4%, 51.5%] | +0.50% [+0.35%, +0.65%] | 733 | 3.7 |
| same_sub_industry | 62.2% [59.8%, 64.7%] | 67.7% [64.1%, 71.1%] | 48.5% [45.9%, 51.3%] | +0.82% [+0.68%, +0.97%] | 688 | 5.3 |

| Comparison (paired) | Score | Difference [95% CI] | Verdict |
|---|---|---|---|
| network - price_correlation | hit_rate | -5.5 pts [-7.9 pts, -3.0 pts] | b better |
| network - price_correlation | portfolio_hit_rate | -5.5 pts [-9.3 pts, -1.5 pts] | b better |
| network - price_correlation | hit_rate_day1 | +0.2 pts [-2.2 pts, +2.3 pts] | no clear difference |
| same_sub_industry - random | hit_rate | +12.5 pts [+9.2 pts, +15.5 pts] | a better |
| same_sub_industry - random | portfolio_hit_rate | +17.4 pts [+12.1 pts, +22.5 pts] | a better |
| same_sub_industry - random | hit_rate_day1 | -1.3 pts [-4.2 pts, +1.7 pts] | no clear difference |
| same_sub_industry - same_sector_random | hit_rate | +5.8 pts [+2.9 pts, +8.5 pts] | a better |
| same_sub_industry - same_sector_random | portfolio_hit_rate | +10.0 pts [+5.7 pts, +14.4 pts] | a better |
| same_sub_industry - same_sector_random | hit_rate_day1 | -0.9 pts [-3.5 pts, +1.8 pts] | no clear difference |
| same_sub_industry - price_correlation | hit_rate | -3.7 pts [-6.3 pts, -1.3 pts] | b better |
| same_sub_industry - price_correlation | portfolio_hit_rate | -2.6 pts [-6.7 pts, +1.3 pts] | no clear difference |
| same_sub_industry - price_correlation | hit_rate_day1 | -1.1 pts [-3.5 pts, +1.4 pts] | no clear difference |
| same_sub_industry - network | hit_rate | +1.4 pts [-1.2 pts, +4.2 pts] | no clear difference |
| same_sub_industry - network | portfolio_hit_rate | +2.8 pts [-1.5 pts, +7.7 pts] | no clear difference |
| same_sub_industry - network | hit_rate_day1 | -1.0 pts [-3.9 pts, +1.8 pts] | no clear difference |

### Sentiment events: 1,849 test events used (of 1,889); best baseline = same_sector_random

| Method | Hit rate (day 0+1) | Group hit rate | Hit rate (day 1 only) | Mean signed return | Events | Companies/event |
|---|---|---|---|---|---|---|
| network | 49.9% [48.6%, 51.2%] | 50.7% [48.5%, 52.9%] | 50.0% [48.8%, 51.2%] | -0.02% [-0.09%, +0.04%] | 1,849 | 4.4 |
| network_fdr_only | 48.2% [41.3%, 55.1%] | 49.0% [42.3%, 56.1%] | 47.2% [40.3%, 54.1%] | -0.35% [-0.70%, +0.01%] | 196 | 1.1 |
| price_correlation | 49.1% [47.7%, 50.8%] | 48.9% [46.5%, 51.2%] | 48.5% [46.8%, 50.1%] | -0.02% [-0.11%, +0.08%] | 1,760 | 4.4 |
| random | 49.5% [48.1%, 50.8%] | 49.2% [46.8%, 51.5%] | 50.2% [49.0%, 51.6%] | +0.01% [-0.05%, +0.07%] | 1,844 | 3.6 |
| same_sector_random | 49.5% [48.0%, 50.8%] | 49.6% [47.3%, 52.0%] | 49.2% [47.7%, 50.8%] | -0.01% [-0.09%, +0.07%] | 1,846 | 3.6 |
| same_sub_industry | 50.0% [48.4%, 51.7%] | 49.6% [47.3%, 52.0%] | 48.4% [46.7%, 50.2%] | +0.08% [-0.02%, +0.19%] | 1,708 | 4.5 |

| Comparison (paired) | Score | Difference [95% CI] | Verdict |
|---|---|---|---|
| network - same_sector_random | hit_rate | +0.5 pts [-1.4 pts, +2.3 pts] | no clear difference |
| network - same_sector_random | portfolio_hit_rate | +1.1 pts [-2.2 pts, +4.2 pts] | no clear difference |
| network - same_sector_random | hit_rate_day1 | +0.8 pts [-1.1 pts, +2.6 pts] | no clear difference |
| same_sub_industry - random | hit_rate | +0.4 pts [-1.7 pts, +2.5 pts] | no clear difference |
| same_sub_industry - random | portfolio_hit_rate | +0.1 pts [-3.2 pts, +3.3 pts] | no clear difference |
| same_sub_industry - random | hit_rate_day1 | -1.8 pts [-3.9 pts, +0.3 pts] | no clear difference |
| same_sub_industry - same_sector_random | hit_rate | +0.6 pts [-1.4 pts, +2.5 pts] | no clear difference |
| same_sub_industry - same_sector_random | portfolio_hit_rate | -0.1 pts [-3.3 pts, +2.8 pts] | no clear difference |
| same_sub_industry - same_sector_random | hit_rate_day1 | -0.8 pts [-2.8 pts, +1.1 pts] | no clear difference |
| same_sub_industry - network | hit_rate | +0.1 pts [-2.0 pts, +2.0 pts] | no clear difference |
| same_sub_industry - network | portfolio_hit_rate | -0.9 pts [-4.2 pts, +2.2 pts] | no clear difference |
| same_sub_industry - network | hit_rate_day1 | -1.4 pts [-3.5 pts, +0.7 pts] | no clear difference |

## 7. Q5 - Case studies

### SVB collapse (2023-03-08 to 2023-03-17), story sign -1

| Sub-industry prediction (same in both modes) | Value |
|---|---|
| Source used | FRC |
| Sub-industry | Regional Banks |
| Members | 7 |
| Members' mean move, news direction | +32.26% |
| Other companies' mean move | -1.61% |
| Random group of same size, 95th pct | +7.62% |
| Permutation p | 0.0005 |
| Members in actual top 10 | 5 (random 0.5) |

| Mode | Network source | Events in window | Top-10 overlap | Spearman | Pred. top-10 move | Predicted top 10 |
|---|---|---|---|---|---|---|
| shock | FRC (no network links) | none | n/a | n/a | n/a | n/a |
| sentiment | SBNY | 2023-03-10 (+) | 0 (random 0.7) | -0.145 (null 95% 0.137) | -1.22% | SWKS, DAL, FSLR, AVY, J, WAB, LUV, MSI, RSG, ROL |

Actual top 10 (news direction): PACW -99.2%, KEY -35.4%, TFC -30.0%, USB -25.9%, HBAN -25.4%, FITB -25.2%, BE -21.5%, URI -18.5%, CFG -16.0%, MOS -15.7%

### Nvidia earnings (2023-05-24 to 2023-05-26), story sign +1

| Sub-industry prediction (same in both modes) | Value |
|---|---|
| Source used | NVDA |
| Sub-industry | Semiconductors |
| Members | 12 |
| Members' mean move, news direction | +7.02% |
| Other companies' mean move | -0.79% |
| Random group of same size, 95th pct | +2.57% |
| Permutation p | 0.0005 |
| Members in actual top 10 | 4 (random 0.8) |

| Mode | Network source | Events in window | Top-10 overlap | Spearman | Pred. top-10 move | Predicted top 10 |
|---|---|---|---|---|---|---|
| shock | NVDA | 2023-05-25 (+) | 4 (random 0.7) | 0.481 (null 95% 0.142) | +8.82% | MPWR, MRVL, AMAT, LRCX, AMD, KLAC, ADI, TER, ADBE, ZBRA |
| sentiment | NVDA | none | 2 (random 0.7) | 0.280 (null 95% 0.130) | +4.95% | BE, AMD, JBL, KLAC, CRM, OKTA, ON, AMAT, ADSK, VRT |

Actual top 10 (news direction): MRVL +31.8%, MPWR +18.4%, ANET +17.0%, VRT +17.0%, AVGO +14.6%, AMD +13.9%, COHR +12.4%, LITE +10.8%, ADBE +9.2%, WDAY +9.1%

## 8. Spread by news type

### Shock events (average day: 3.8% of companies move > 2 sd)

| News type | Share of other companies moving [95% CI] | Own move, event direction | Events |
|---|---|---|---|
| product_launch | 6.2% [2.7%, 10.7%] | +5.59% [+4.11%, +7.17%] | 16 |
| earnings | 5.9% [5.6%, 6.1%] | +6.70% [+6.35%, +7.03%] | 846 |
| policy | 5.7% [2.8%, 9.2%] | +4.58% [+3.55%, +5.79%] | 14 |
| other | 5.6% [5.3%, 5.9%] | +5.06% [+4.83%, +5.29%] | 1,021 |
| contract_order | 5.1% [3.0%, 8.4%] | +5.44% [+4.00%, +6.96%] | 17 |
| guidance | 4.6% [3.6%, 5.8%] | +6.29% [+5.25%, +7.41%] | 53 |
| merger | 4.5% [3.9%, 5.3%] | +6.18% [+5.49%, +7.02%] | 110 |
| legal | 4.1% [2.6%, 5.6%] | +3.29% [+2.24%, +4.26%] | 12 |

### Sentiment events (average day: 3.8% of companies move > 2 sd)

| News type | Share of other companies moving [95% CI] | Own move, event direction | Events |
|---|---|---|---|
| earnings | 5.2% [5.0%, 5.4%] | +0.70% [+0.48%, +0.94%] | 1,356 |
| product_launch | 3.9% [2.4%, 5.9%] | -0.01% [-0.78%, +0.78%] | 39 |
| other | 3.8% [3.6%, 3.9%] | +0.40% [+0.31%, +0.48%] | 3,710 |
| legal | 3.7% [2.7%, 4.9%] | -0.26% [-0.78%, +0.22%] | 50 |
| policy | 3.6% [2.1%, 5.5%] | +1.41% [+0.48%, +2.29%] | 19 |
| guidance | 3.5% [2.8%, 4.3%] | +0.57% [-0.14%, +1.27%] | 77 |
| merger | 3.4% [2.9%, 3.9%] | -0.01% [-0.46%, +0.41%] | 154 |
| contract_order | 3.2% [2.8%, 3.7%] | -0.03% [-0.46%, +0.40%] | 137 |

## 9. Pipeline checks

PASS 17 · WARN 4 · FAIL 0

| Step | Status | Check | Value |
|---|---|---|---|
| 1_prepare_data | PASS | companies with >=20 news days | 136 of 183 |
| 1_prepare_data | WARN | companies missing price files | P, FDXF, FERG, GEV, HONA, PLTR, Q, SNDK, STX, SW, STLD, TDY, TXT, TDG, VLTO, WM, SIVB |
| 1_prepare_data | PASS | daily mean abnormal return ~ 0 | 2.61e-17 |
| 1_prepare_data | PASS | abnormal-return sd within 0.5%-5% per day | median 1.56%, range 0.73% to 5.40% |
| 2_nlp | PASS | sentiment class shares within 5%-90% | positive 22%, negative 16%, neutral 62% |
| 2_nlp | PASS | [shock] events found | 2,089 |
| 2_nlp | PASS | [sentiment] events found | 5,542 |
| 2_nlp | PASS | relations file valid (known tickers and relation names, pair named in its sentence) | 0 invalid rows dropped, 0 pairs not in their sentence |
| 2_nlp | PASS | relations found | 1307 |
| 3_networks | PASS | [shock] companies move with their own news | +5.85% |
| 3_networks | PASS | [shock] placebo (fake event days) edges | 0 fake vs 353 real edges |
| 3_networks | WARN | [shock] known pairs positive with p<0.05 | 3 of 7 tested |
| 3_networks | PASS | [shock] same-sector share of edges above random | 54% of edges vs 35% of all tested pairs |
| 3_networks | PASS | [sentiment] companies move with their own news | +0.46% |
| 3_networks | PASS | [sentiment] placebo (fake event days) edges | 0 fake vs 18 real edges |
| 3_networks | WARN | [sentiment] known pairs positive with p<0.05 | 1 of 3 tested |
| 3_networks | WARN | [sentiment] same-sector share of edges above random | 33% of edges vs 34% of all tested pairs |
| 4_analysis | PASS | [shock] random baseline hit rate ~50% | 49.8% [47.7%, 51.9%] |
| 4_analysis | PASS | [sentiment] random baseline hit rate ~50% | 49.5% [48.1%, 50.8%] |
| 5_figures | PASS | chart data has no missing values | none missing |
| 6_build_site | PASS | chart data used by the site exists | all present |
