# Mục 4.1 trên pipeline log1p: bảng tự sinh

Sinh bởi `scripts/fu_v3_log1p/make_tables.py` từ `results/fu_v3_log1p_smoke`. 1 seed × 1 họ, K = 20, S = 4, cấu hình `smoke`. Calibration; ngưỡng Youden chọn trên validation cho từng trạng thái, trừ khi ghi "ngưỡng 0".

## Kiểm tra

```json
{
 "exactness": [
  {
   "policy": "shard_full",
   "states": 20,
   "failures": 0,
   "final_bit_exact": 1,
   "chains": 1,
   "batch_matches_shard_full": null
  },
  {
   "policy": "shard_fixed",
   "states": 20,
   "failures": 0,
   "final_bit_exact": 1,
   "chains": 1,
   "batch_matches_shard_full": null
  },
  {
   "policy": "utility_stop",
   "states": 20,
   "failures": 0,
   "final_bit_exact": 1,
   "chains": 1,
   "batch_matches_shard_full": null
  },
  {
   "policy": "batch_full_2",
   "states": 8,
   "failures": 0,
   "final_bit_exact": 1,
   "chains": 1,
   "batch_matches_shard_full": 1
  },
  {
   "policy": "batch_full_5",
   "states": 4,
   "failures": 0,
   "final_bit_exact": 1,
   "chains": 1,
   "batch_matches_shard_full": 1
  }
 ],
 "batch_full_2_final_quality_equals_shard_full": true,
 "batch_full_5_final_quality_equals_shard_full": true
}
```

## Đối chiếu mô hình sau xóa

| Chính sách | Số trạng thái được kiểm tra | Số trạng thái sai lệch | Ensemble cuối trùng bit | Trùng bit với Shard Full |
|---|---:|---:|---:|---:|
| Shard Full | 20 | 0 | 1/1 | – |
| Shard Fixed | 20 | 0 | 1/1 | – |
| Utility Stop | 20 | 0 | 1/1 | – |
| Batch Full 2 | 8 | 0 | 1/1 | 1/1 |
| Batch Full 5 | 4 | 0 | 1/1 | 1/1 |

## Macro-F1 sau yêu cầu cuối (ngưỡng Youden)

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Spread | 0,9463 | 0,9323 | 0,8427 | 0,8397 | 0,9370 |

## FPR sau yêu cầu cuối (ngưỡng Youden)

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Spread | 0,0812 | 0,0842 | 0,0545 | 0,0580 | 0,1073 |

## Recall attack sau yêu cầu cuối (ngưỡng Youden)

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Spread | 0,9750 | 0,9624 | 0,8531 | 0,8507 | 0,9748 |

## Macro-F1 ở ngưỡng 0

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Spread | 0,8734 | 0,8689 | 0,8654 | 0,8651 | 0,8662 |

## FPR ở ngưỡng 0

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Spread | 0,3014 | 0,3123 | 0,3202 | 0,3216 | 0,3188 |

## Không phụ thuộc ngưỡng (trung bình)

| Họ | Mô hình | ROC-AUC | AP (normal) | AP (attack) | FPR @ recall 0,95 | FPR @ recall 0,99 |
|---|---:|---:|---:|---:|---:|---:|
| Spread | Model đơn | 0,9706 | 0,9314 | 0,9883 | 0,0575 | 0,3248 |
| Spread | Shard Full | 0,9709 | 0,9290 | 0,9890 | 0,0821 | 0,3241 |
| Spread | Shard Fixed | 0,9587 | 0,8869 | 0,9848 | 0,1688 | 0,4686 |
| Spread | Utility Stop | 0,9639 | 0,9030 | 0,9862 | 0,1451 | 0,3232 |
| Spread | Original (không xóa) | 0,9656 | 0,9227 | 0,9868 | 0,0900 | 0,3244 |

## Chi phí dòng × vòng so với model đơn train lại sau mỗi yêu cầu (%)

| Họ | Shard Full | Shard Fixed | Utility Stop | Batch Full 2 | Batch Full 5 |
|---|---:|---:|---:|---:|---:|
| Spread | 24,8 | 16,5 | 14,1 | 24,5 | 12,0 |

## Độ trễ chờ gom lô

| Chính sách | Trung bình | Lớn nhất |
|---|---:|---:|
| Batch Full 2 | 1,00 | 1,85 |
| Batch Full 5 | 2,15 | 4,95 |

## Utility Stop

| Họ | Số vòng pha 1 TB / yêu cầu | Vòng dự phòng TB / chuỗi | Số bước kết thúc chưa đạt ok() (tổng 1 seed) |
|---|---:|---:|---:|
| Spread | 1,45 | 0,0 | 0 |

## Chênh lệch ghép cặp (KTC bootstrap 95 % theo seed; Gộp = 1 chuỗi)

| Ứng viên − tham chiếu | Họ | Chỉ số | Trung bình | KTC 95 % | + / 0 / − |
|---|---:|---:|---:|---:|---:|
| Shard Full − Model đơn | Spread | cal_macro_f1 | -0,0139 | [-0,0139; -0,0139] | 0/0/1 |
| Shard Full − Model đơn | Spread | cal_fpr | +0,0030 | [+0,0030; +0,0030] | 1/0/0 |
| Shard Full − Model đơn | Spread | cal_roc_auc | +0,0003 | [+0,0003; +0,0003] | 1/0/0 |
| Shard Full − Model đơn | Spread | cal_ap_normal | -0,0024 | [-0,0024; -0,0024] | 0/0/1 |
| Shard Full − Model đơn | Spread | cal_fpr_at_recall_95 | +0,0246 | [+0,0246; +0,0246] | 1/0/0 |
| Shard Full − Model đơn | Gộp | cal_macro_f1 | -0,0139 | [-0,0139; -0,0139] | 0/0/1 |
| Shard Full − Model đơn | Gộp | cal_fpr | +0,0030 | [+0,0030; +0,0030] | 1/0/0 |
| Shard Full − Model đơn | Gộp | cal_roc_auc | +0,0003 | [+0,0003; +0,0003] | 1/0/0 |
| Shard Full − Model đơn | Gộp | cal_ap_normal | -0,0024 | [-0,0024; -0,0024] | 0/0/1 |
| Shard Full − Model đơn | Gộp | cal_fpr_at_recall_95 | +0,0246 | [+0,0246; +0,0246] | 1/0/0 |
| Shard Fixed − Shard Full | Spread | cal_macro_f1 | -0,0896 | [-0,0896; -0,0896] | 0/0/1 |
| Shard Fixed − Shard Full | Spread | cal_fpr | -0,0297 | [-0,0297; -0,0297] | 0/0/1 |
| Shard Fixed − Shard Full | Spread | cal_roc_auc | -0,0123 | [-0,0123; -0,0123] | 0/0/1 |
| Shard Fixed − Shard Full | Spread | cal_ap_normal | -0,0421 | [-0,0421; -0,0421] | 0/0/1 |
| Shard Fixed − Shard Full | Spread | cal_fpr_at_recall_95 | +0,0867 | [+0,0867; +0,0867] | 1/0/0 |
| Shard Fixed − Shard Full | Gộp | cal_macro_f1 | -0,0896 | [-0,0896; -0,0896] | 0/0/1 |
| Shard Fixed − Shard Full | Gộp | cal_fpr | -0,0297 | [-0,0297; -0,0297] | 0/0/1 |
| Shard Fixed − Shard Full | Gộp | cal_roc_auc | -0,0123 | [-0,0123; -0,0123] | 0/0/1 |
| Shard Fixed − Shard Full | Gộp | cal_ap_normal | -0,0421 | [-0,0421; -0,0421] | 0/0/1 |
| Shard Fixed − Shard Full | Gộp | cal_fpr_at_recall_95 | +0,0867 | [+0,0867; +0,0867] | 1/0/0 |
| Utility Stop − Shard Full | Spread | cal_macro_f1 | -0,0927 | [-0,0927; -0,0927] | 0/0/1 |
| Utility Stop − Shard Full | Spread | cal_fpr | -0,0262 | [-0,0262; -0,0262] | 0/0/1 |
| Utility Stop − Shard Full | Spread | cal_roc_auc | -0,0070 | [-0,0070; -0,0070] | 0/0/1 |
| Utility Stop − Shard Full | Spread | cal_ap_normal | -0,0260 | [-0,0260; -0,0260] | 0/0/1 |
| Utility Stop − Shard Full | Spread | cal_fpr_at_recall_95 | +0,0631 | [+0,0631; +0,0631] | 1/0/0 |
| Utility Stop − Shard Full | Gộp | cal_macro_f1 | -0,0927 | [-0,0927; -0,0927] | 0/0/1 |
| Utility Stop − Shard Full | Gộp | cal_fpr | -0,0262 | [-0,0262; -0,0262] | 0/0/1 |
| Utility Stop − Shard Full | Gộp | cal_roc_auc | -0,0070 | [-0,0070; -0,0070] | 0/0/1 |
| Utility Stop − Shard Full | Gộp | cal_ap_normal | -0,0260 | [-0,0260; -0,0260] | 0/0/1 |
| Utility Stop − Shard Full | Gộp | cal_fpr_at_recall_95 | +0,0631 | [+0,0631; +0,0631] | 1/0/0 |
| Original (không xóa) − Model đơn | Spread | cal_macro_f1 | -0,0093 | [-0,0093; -0,0093] | 0/0/1 |
| Original (không xóa) − Model đơn | Spread | cal_fpr | +0,0262 | [+0,0262; +0,0262] | 1/0/0 |
| Original (không xóa) − Model đơn | Spread | cal_roc_auc | -0,0051 | [-0,0051; -0,0051] | 0/0/1 |
| Original (không xóa) − Model đơn | Spread | cal_ap_normal | -0,0087 | [-0,0087; -0,0087] | 0/0/1 |
| Original (không xóa) − Model đơn | Spread | cal_fpr_at_recall_95 | +0,0325 | [+0,0325; +0,0325] | 1/0/0 |
| Original (không xóa) − Model đơn | Gộp | cal_macro_f1 | -0,0093 | [-0,0093; -0,0093] | 0/0/1 |
| Original (không xóa) − Model đơn | Gộp | cal_fpr | +0,0262 | [+0,0262; +0,0262] | 1/0/0 |
| Original (không xóa) − Model đơn | Gộp | cal_roc_auc | -0,0051 | [-0,0051; -0,0051] | 0/0/1 |
| Original (không xóa) − Model đơn | Gộp | cal_ap_normal | -0,0087 | [-0,0087; -0,0087] | 0/0/1 |
| Original (không xóa) − Model đơn | Gộp | cal_fpr_at_recall_95 | +0,0325 | [+0,0325; +0,0325] | 1/0/0 |
