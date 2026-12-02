# B1: `immediate_fixed` vs `edf`, `dt_queue`

Blocks 81/81; every chain exact: True; smoke: False; sources changed since lock: none.

## Per arm

| Arm | Joint success | Rate | Late only | Over budget only | Both | Service (s) | Latency p95 mean (s) | Full requests | F1 cal. | FPR cal. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dt_queue` | 884/972 | 0.909 | 63 | 21 | 4 | 3150.7 | 11.35 | 330 | 0.9509 | 0.0756 |
| `edf` | 862/972 | 0.887 | 78 | 23 | 9 | 3174.6 | 10.93 | 325 | 0.9512 | 0.0756 |
| `immediate` | 337/972 | 0.347 | 354 | 169 | 112 | 4472.9 | 19.23 | 972 | 0.9545 | 0.0715 |
| `immediate_fixed` | 941/972 | 0.968 | 21 | 10 | 0 | 2776.6 | 8.57 | 0 | 0.9510 | 0.0768 |

## B1-J: joint success per block, X - `immediate_fixed` (two-sided Wilcoxon, Holm)

| X | Mean Δ | CI 95 % | SD | W/T/L | p | p Holm | Verdict |
|---|---:|---|---:|---|---:|---:|---|
| `edf` | -0.98 | [-1.40; -0.60] | 1.83 | 2/49/30 | 0.0000 | 0.0000 | immediate_fixed higher |
| `dt_queue` | -0.70 | [-1.02; -0.42] | 1.39 | 3/48/30 | 0.0000 | 0.0000 | immediate_fixed higher |

## B1-Q: calibration macro-F1, X - `immediate_fixed` (two-sided Wilcoxon, Holm)

| X | Mean Δ | CI 95 % | SD | W/T/L | p | p Holm | Verdict |
|---|---:|---|---:|---|---:|---:|---|
| `edf` | +0.0002 | [-0.0005; +0.0007] | 0.0028 | 31/36/14 | 0.0185 | 0.0371 | edf higher |
| `dt_queue` | -0.0001 | [-0.0008; +0.0005] | 0.0032 | 29/33/19 | 0.1821 | 0.1821 | not detected |

## Descriptive: calibration FPR, X - `immediate_fixed`

| X | Mean Δ | CI 95 % |
|---|---:|---|
| `edf` | -0.0011 | [-0.0020; -0.0003] |
| `dt_queue` | -0.0012 | [-0.0022; -0.0002] |

## Descriptive: J difference by family, load and environment

| Pair \ family | concentrated | proportional | spread |
|---|---:|---:|---:|
| `edf - immediate_fixed` | -0.52 | -1.22 | -1.19 |
| `dt_queue - immediate_fixed` | -0.56 | -0.63 | -0.93 |
| `dt_queue - edf` | -0.04 | +0.59 | +0.26 |
| `edf - immediate` | +8.00 | +6.78 | +4.67 |
| `immediate_fixed - immediate` | +8.52 | +8.00 | +5.85 |

| Pair \ load | 0.2 | 0.5 | 1 |
|---|---:|---:|---:|
| `edf - immediate_fixed` | -2.00 | -0.48 | -0.44 |
| `dt_queue - immediate_fixed` | -1.30 | -0.56 | -0.26 |
| `dt_queue - edf` | +0.70 | -0.07 | +0.19 |
| `edf - immediate` | +5.52 | +6.70 | +7.22 |
| `immediate_fixed - immediate` | +7.52 | +7.19 | +7.67 |

| Pair \ environment | gradual_clients | jitter_bandwidth | none |
|---|---:|---:|---:|
| `edf - immediate_fixed` | -0.78 | -2.00 | -0.15 |
| `dt_queue - immediate_fixed` | -0.48 | -1.59 | -0.04 |
| `dt_queue - edf` | +0.30 | +0.41 | +0.11 |
| `edf - immediate` | +6.41 | +7.07 | +5.96 |
| `immediate_fixed - immediate` | +7.19 | +9.07 | +6.11 |

## Descriptive: requests whose batch went over the pooled budget, by environment

| Arm | none | gradual_clients | jitter_bandwidth |
|---|---:|---:|---:|
| `dt_queue` | 0 | 4 | 21 |
| `edf` | 0 | 5 | 27 |
| `immediate` | 91 | 87 | 103 |
| `immediate_fixed` | 0 | 0 | 10 |

## Descriptive: pairs to compare with C1/C2 (new seeds, new run)

| Pair | Mean Δ J | CI 95 % | W/T/L | Mean Δ F1 | CI 95 % |
|---|---:|---|---|---:|---|
| `dt_queue - edf` | +0.27 | [-0.01; +0.57] | 19/54/8 | -0.0003 | [-0.0007; +0.0001] |
| `edf - immediate` | +6.48 | [+5.91; +7.05] | 81/0/0 | -0.0033 | [-0.0039; -0.0028] |
| `immediate_fixed - immediate` | +7.46 | [+6.96; +7.96] | 81/0/0 | -0.0035 | [-0.0039; -0.0031] |
