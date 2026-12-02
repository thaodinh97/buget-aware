# Bảng FU: unlearn chính xác theo shard so với retrain và original

Sinh bởi `scripts/fu_table/make_fu_table.py` từ `results/fu_table_smoke`. Protocol: `docs/fu_table_plan.md`.

> **SMOKE, không phải bằng chứng.** Chỉ kiểm tra đường ống và thời gian chạy.

- Tập đánh giá: **calibration**; đơn vị: 1 (seed × họ chuỗi); 3 yêu cầu sample-level mỗi chuỗi, xử lý lần lượt từng yêu cầu.
- Ô = trung bình theo đơn vị [khoảng tin cậy bootstrap 95 % theo đơn vị]. Phân vị p95: gộp mọi yêu cầu, khoảng tin cậy bằng lấy mẫu lại đơn vị.
- "Retrain" của các hàng ensemble là ensemble S shard train lại từ đầu trên dữ liệu còn lại (cùng seed, R_base vòng); của các hàng model đơn là model đơn train lại từ đầu.

## Chất lượng

| Mô hình | Trùng bit với retrain | Trùng bit với retrain cùng số vòng | Trùng dự đoán với retrain (eval) | Trùng dự đoán với retrain (F) | MAE P(attack) trên F so với retrain | Macro-F1 | FPR | Recall attack | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original (trước khi xóa) | 0.000 | – | 0.9991 | 1.0000 | 0.0011 | 0.9551 | 0.0670 | 0.9788 | 0.9832 |
| Retrain từ đầu trên D \ F (chuẩn) | 1.000 | – | 1.0000 | 1.0000 | 0.0000 | 0.9548 | 0.0679 | 0.9789 | 0.9827 |
| Unlearn `shard_full` | 1.000 | 1.000 | 1.0000 | 1.0000 | 0.0000 | 0.9548 | 0.0679 | 0.9789 | 0.9827 |
| Unlearn `shard_fixed` | 0.000 | 1.000 | 0.9971 | 0.9989 | 0.0015 | 0.9544 | 0.0719 | 0.9798 | 0.9829 |
| Original, model đơn (không shard) | 0.000 | – | 0.9924 | 0.9995 | 0.0019 | 0.9537 | 0.0531 | 0.9730 | 0.9845 |
| Retrain, model đơn (không shard) | 1.000 | – | 1.0000 | 1.0000 | 0.0000 | 0.9557 | 0.0614 | 0.9777 | 0.9838 |

## Chi phí và độ trễ

| Mô hình | Thời gian xử lý / yêu cầu (s) | p95 thời gian xử lý (s) | p95 độ trễ FIFO, tải 0.2 F (s) | p95 độ trễ FIFO, tải 1 F (s) | Dòng × vòng / yêu cầu |
|---|---:|---:|---:|---:|---:|
| Retrain từ đầu trên D \ F (chuẩn) | 16.78 | 17.19 | 48.24 | 46.38 | 2269900 |
| Unlearn `shard_full` | 4.23 | 7.56 | 11.43 | 9.57 | 553473 |
| Unlearn `shard_fixed` | 2.08 | 3.82 | 5.36 | 3.82 | 276737 |
| Retrain, model đơn (không shard) | 16.18 | 16.18 | – | – | 2249140 |

Thời gian xử lý = thao tác + chọn lại ngưỡng trên validation. `retrain_single` chỉ chạy một lần mỗi đơn vị (sau yêu cầu cuối), nên không có độ trễ FIFO. Độ trễ FIFO tính từ thời gian đo được, một yêu cầu mỗi thao tác, không gom lô (khác arm `immediate` của C1/C2).

## Chênh lệch ghép cặp theo đơn vị

| Mô hình | So với | Δ macro-F1 | Δ FPR | Δ recall attack | Δ ROC-AUC |
|---|---|---:|---:|---:|---:|
| Original (trước khi xóa) | Retrain từ đầu trên D \ F (chuẩn) | 0.0002 | -0.0009 | -0.0001 | 0.0005 |
| Unlearn `shard_full` | Retrain từ đầu trên D \ F (chuẩn) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Unlearn `shard_fixed` | Retrain từ đầu trên D \ F (chuẩn) | -0.0004 | 0.0039 | 0.0009 | 0.0002 |
| Original, model đơn (không shard) | Retrain, model đơn (không shard) | -0.0021 | -0.0083 | -0.0047 | 0.0007 |
| Retrain, model đơn (không shard) | Retrain từ đầu trên D \ F (chuẩn) | 0.0009 | -0.0065 | -0.0012 | 0.0011 |

| Unlearn | Retrain / unlearn, thời gian | Retrain / unlearn, dòng × vòng |
|---|---:|---:|
| Unlearn `shard_full` | 3.97× | 4.10× |
| Unlearn `shard_fixed` | 8.08× | 8.20× |

Thời gian fit original: ensemble 18.79 s, model đơn 16.98 s (trung bình); F (thời gian full của shard lớn nhất) 7.96 s.
