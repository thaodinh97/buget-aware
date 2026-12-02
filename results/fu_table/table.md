# Bảng FU: unlearn chính xác theo shard so với retrain và original

Sinh bởi `scripts/fu_table/make_fu_table.py` từ `results/fu_table`. Protocol: `docs/fu_table_plan.md`.

- Đơn vị: 20 (seed × họ chuỗi); 12 yêu cầu sample-level mỗi chuỗi, xử lý lần lượt từng yêu cầu. Tập đánh giá: calibration, test.
- Ô = trung bình theo đơn vị [khoảng tin cậy bootstrap 95 % theo đơn vị]. Phân vị p95: gộp mọi yêu cầu, khoảng tin cậy bằng lấy mẫu lại đơn vị.
- "Retrain" của các hàng ensemble là ensemble S shard train lại từ đầu trên dữ liệu còn lại (cùng seed, R_base vòng); của các hàng model đơn là model đơn train lại từ đầu. F = các dòng train đã xóa.

## Độ khớp với retrain

| Mô hình | Trùng bit với retrain | Trùng bit với retrain cùng số vòng | Trùng dự đoán với retrain trên F | MAE P(attack) trên F so với retrain |
|---|---:|---:|---:|---:|
| Original (trước khi xóa) | 0.000 | – | 0.9995 [0.9993, 0.9996] | 0.0016 [0.0011, 0.0020] |
| Retrain từ đầu trên D \ F (chuẩn) | chuẩn | – | chuẩn | chuẩn |
| Unlearn `shard_full` | 1.000 | 1.000 | 1.0000 | 0.0000 |
| Unlearn `shard_fixed` | 0.000 | 1.000 | 0.9986 [0.9981, 0.9990] | 0.0029 [0.0023, 0.0036] |
| Original, model đơn (không shard) | 0.000 | – | 0.9987 [0.9984, 0.9989] | 0.0057 [0.0041, 0.0077] |
| Retrain, model đơn (không shard) | chuẩn | – | chuẩn | chuẩn |

## Utility trên calibration

| Mô hình | Trùng dự đoán với retrain | Macro-F1 | FPR | Recall attack | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Original (trước khi xóa) | 0.9962 [0.9948, 0.9973] | 0.9544 [0.9539, 0.9549] | 0.0728 [0.0716, 0.0741] | 0.9801 [0.9795, 0.9808] | 0.9824 [0.9820, 0.9828] |
| Retrain từ đầu trên D \ F (chuẩn) | chuẩn | 0.9551 [0.9540, 0.9565] | 0.0721 [0.0703, 0.0741] | 0.9805 [0.9791, 0.9823] | 0.9822 [0.9819, 0.9826] |
| Unlearn `shard_full` | 1.0000 | 0.9551 [0.9540, 0.9565] | 0.0721 [0.0703, 0.0741] | 0.9805 [0.9791, 0.9823] | 0.9822 [0.9819, 0.9826] |
| Unlearn `shard_fixed` | 0.9927 [0.9911, 0.9941] | 0.9480 [0.9464, 0.9493] | 0.0741 [0.0717, 0.0764] | 0.9743 [0.9722, 0.9763] | 0.9792 [0.9785, 0.9799] |
| Original, model đơn (không shard) | 0.9914 [0.9903, 0.9925] | 0.9569 [0.9554, 0.9586] | 0.0627 [0.0594, 0.0660] | 0.9792 [0.9772, 0.9814] | 0.9842 [0.9837, 0.9846] |
| Retrain, model đơn (không shard) | chuẩn | 0.9557 [0.9534, 0.9582] | 0.0624 [0.0591, 0.0658] | 0.9779 [0.9752, 0.9809] | 0.9838 [0.9834, 0.9842] |

Chênh lệch ghép cặp theo đơn vị (calibration):

| Mô hình | So với | Δ macro-F1 | Δ FPR | Δ recall attack | Δ ROC-AUC |
|---|---|---:|---:|---:|---:|
| Original (trước khi xóa) | Retrain từ đầu trên D \ F (chuẩn) | -0.0007 [-0.0022, 0.0006] | 0.0006 [-0.0018, 0.0031] | -0.0004 [-0.0024, 0.0012] | 0.0002 [-0.0003, 0.0006] |
| Unlearn `shard_full` | Retrain từ đầu trên D \ F (chuẩn) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Unlearn `shard_fixed` | Retrain từ đầu trên D \ F (chuẩn) | -0.0071 [-0.0087, -0.0056] | 0.0019 [-0.0008, 0.0048] | -0.0062 [-0.0084, -0.0040] | -0.0031 [-0.0038, -0.0023] |
| Original, model đơn (không shard) | Retrain, model đơn (không shard) | 0.0012 [-0.0014, 0.0039] | 0.0003 [-0.0034, 0.0038] | 0.0013 [-0.0016, 0.0043] | 0.0004 [-0.0002, 0.0009] |
| Retrain, model đơn (không shard) | Retrain từ đầu trên D \ F (chuẩn) | 0.0006 [-0.0015, 0.0030] | -0.0097 [-0.0137, -0.0056] | -0.0026 [-0.0053, 0.0005] | 0.0016 [0.0011, 0.0021] |

## Utility trên test (chưa từng dùng trước lần chạy này)

| Mô hình | Trùng dự đoán với retrain | Macro-F1 | FPR | Recall attack | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Original (trước khi xóa) | 0.9969 [0.9961, 0.9977] | 0.9654 [0.9651, 0.9657] | 0.0598 [0.0585, 0.0611] | 0.9869 [0.9864, 0.9873] | 0.9887 [0.9884, 0.9890] |
| Retrain từ đầu trên D \ F (chuẩn) | chuẩn | 0.9663 [0.9655, 0.9674] | 0.0581 [0.0563, 0.0599] | 0.9872 [0.9863, 0.9883] | 0.9888 [0.9885, 0.9891] |
| Unlearn `shard_full` | 1.0000 | 0.9663 [0.9655, 0.9674] | 0.0581 [0.0563, 0.0599] | 0.9872 [0.9863, 0.9883] | 0.9888 [0.9885, 0.9891] |
| Unlearn `shard_fixed` | 0.9939 [0.9928, 0.9949] | 0.9602 [0.9590, 0.9612] | 0.0604 [0.0582, 0.0627] | 0.9824 [0.9809, 0.9839] | 0.9866 [0.9862, 0.9870] |
| Original, model đơn (không shard) | 0.9933 [0.9924, 0.9942] | 0.9685 [0.9675, 0.9697] | 0.0475 [0.0447, 0.0501] | 0.9860 [0.9846, 0.9875] | 0.9899 [0.9895, 0.9902] |
| Retrain, model đơn (không shard) | chuẩn | 0.9678 [0.9663, 0.9695] | 0.0462 [0.0435, 0.0491] | 0.9850 [0.9832, 0.9870] | 0.9897 [0.9894, 0.9899] |

Chênh lệch ghép cặp theo đơn vị (test):

| Mô hình | So với | Δ macro-F1 | Δ FPR | Δ recall attack | Δ ROC-AUC |
|---|---|---:|---:|---:|---:|
| Original (trước khi xóa) | Retrain từ đầu trên D \ F (chuẩn) | -0.0009 [-0.0021, 0.0000] | 0.0017 [-0.0005, 0.0040] | -0.0003 [-0.0016, 0.0007] | -0.0001 [-0.0005, 0.0003] |
| Unlearn `shard_full` | Retrain từ đầu trên D \ F (chuẩn) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Unlearn `shard_fixed` | Retrain từ đầu trên D \ F (chuẩn) | -0.0061 [-0.0072, -0.0051] | 0.0024 [-0.0003, 0.0051] | -0.0048 [-0.0063, -0.0032] | -0.0022 [-0.0027, -0.0017] |
| Original, model đơn (không shard) | Retrain, model đơn (không shard) | 0.0007 [-0.0011, 0.0026] | 0.0012 [-0.0021, 0.0041] | 0.0010 [-0.0011, 0.0031] | 0.0002 [-0.0002, 0.0006] |
| Retrain, model đơn (không shard) | Retrain từ đầu trên D \ F (chuẩn) | 0.0015 [0.0000, 0.0031] | -0.0118 [-0.0156, -0.0080] | -0.0021 [-0.0040, -0.0000] | 0.0009 [0.0006, 0.0012] |

## Chi phí và độ trễ

| Mô hình | Thời gian xử lý / yêu cầu (s) | p95 thời gian xử lý (s) | p95 độ trễ FIFO, tải 0.2 F (s) | p95 độ trễ FIFO, tải 1 F (s) | Dòng × vòng / yêu cầu |
|---|---:|---:|---:|---:|---:|
| Retrain từ đầu trên D \ F (chuẩn) | 15.96 [15.67, 16.26] | 17.92 [17.45, 18.63] | 175.76 [169.16, 179.21] | 131.05 [117.65, 143.34] | 2216685 [2205612, 2228461] |
| Unlearn `shard_full` | 4.88 [4.46, 5.31] | 8.39 [8.15, 8.51] | 51.51 [43.81, 54.63] | 23.07 [16.38, 28.00] | 682167 [622334, 744620] |
| Unlearn `shard_fixed` | 2.46 [2.25, 2.68] | 4.23 [4.08, 4.37] | 19.68 [17.06, 22.72] | 6.86 [5.55, 8.28] | 341083 [311167, 372310] |
| Retrain, model đơn (không shard) | 15.36 [14.80, 15.93] | 17.56 [16.44, 18.01] | – | – | 2145092 [2114693, 2169358] |

| Unlearn | Retrain / unlearn, thời gian | Retrain / unlearn, dòng × vòng |
|---|---:|---:|
| Unlearn `shard_full` | 3.40 [3.12, 3.67]× | 3.39 [3.10, 3.68]× |
| Unlearn `shard_fixed` | 6.74 [6.19, 7.28]× | 6.78 [6.20, 7.35]× |

Thời gian xử lý = thao tác + chọn lại ngưỡng trên validation. `retrain_single` chỉ chạy một lần mỗi đơn vị (sau yêu cầu cuối), nên không có độ trễ FIFO. Độ trễ FIFO tính từ thời gian đo được, một yêu cầu mỗi thao tác, không gom lô (khác arm `immediate` của C1/C2).

Thời gian fit original: ensemble 17.19 s, model đơn 16.61 s (trung bình); F (thời gian full của shard lớn nhất) 8.10 s.
