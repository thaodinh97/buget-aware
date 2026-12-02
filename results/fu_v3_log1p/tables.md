# Mục 4.1 trên pipeline log1p: bảng tự sinh

Sinh bởi `scripts/fu_v3_log1p/make_tables.py` từ `results/fu_v3_log1p`. 10 seed × 3 họ, K = 20, S = 4, cấu hình `standard`. Calibration; ngưỡng Youden chọn trên validation cho từng trạng thái, trừ khi ghi "ngưỡng 0".

## Kiểm tra

```json
{
 "deterministic_costs_equal_v3": true,
 "exactness": [
  {
   "policy": "shard_full",
   "states": 600,
   "failures": 0,
   "final_bit_exact": 30,
   "chains": 30,
   "batch_matches_shard_full": null
  },
  {
   "policy": "shard_fixed",
   "states": 600,
   "failures": 0,
   "final_bit_exact": 30,
   "chains": 30,
   "batch_matches_shard_full": null
  },
  {
   "policy": "utility_stop",
   "states": 600,
   "failures": 0,
   "final_bit_exact": 30,
   "chains": 30,
   "batch_matches_shard_full": null
  },
  {
   "policy": "batch_full_2",
   "states": 240,
   "failures": 0,
   "final_bit_exact": 30,
   "chains": 30,
   "batch_matches_shard_full": 30
  },
  {
   "policy": "batch_full_5",
   "states": 120,
   "failures": 0,
   "final_bit_exact": 30,
   "chains": 30,
   "batch_matches_shard_full": 30
  }
 ],
 "batch_full_2_final_quality_equals_shard_full": true,
 "batch_full_5_final_quality_equals_shard_full": true
}
```

## Đối chiếu mô hình sau xóa

| Chính sách | Số trạng thái được kiểm tra | Số trạng thái sai lệch | Ensemble cuối trùng bit | Trùng bit với Shard Full |
|---|---:|---:|---:|---:|
| Shard Full | 600 | 0 | 30/30 | – |
| Shard Fixed | 600 | 0 | 30/30 | – |
| Utility Stop | 600 | 0 | 30/30 | – |
| Batch Full 2 | 240 | 0 | 30/30 | 30/30 |
| Batch Full 5 | 120 | 0 | 30/30 | 30/30 |

## Macro-F1 sau yêu cầu cuối (ngưỡng Youden)

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Proportional | 0,9534 ± 0,0012 | 0,9524 ± 0,0016 | 0,9430 ± 0,0039 | 0,9509 ± 0,0031 | 0,9553 ± 0,0017 |
| Spread | 0,9577 ± 0,0039 | 0,9552 ± 0,0023 | 0,9480 ± 0,0049 | 0,9504 ± 0,0047 | 0,9553 ± 0,0017 |
| Concentrated | 0,9510 ± 0,0029 | 0,9536 ± 0,0013 | 0,9529 ± 0,0009 | 0,9522 ± 0,0022 | 0,9553 ± 0,0017 |

## FPR sau yêu cầu cuối (ngưỡng Youden)

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Proportional | 0,0700 ± 0,0037 | 0,0798 ± 0,0035 | 0,0790 ± 0,0060 | 0,0797 ± 0,0047 | 0,0702 ± 0,0051 |
| Spread | 0,0614 ± 0,0080 | 0,0677 ± 0,0040 | 0,0659 ± 0,0033 | 0,0717 ± 0,0079 | 0,0702 ± 0,0051 |
| Concentrated | 0,0658 ± 0,0091 | 0,0731 ± 0,0034 | 0,0739 ± 0,0022 | 0,0732 ± 0,0042 | 0,0702 ± 0,0051 |

## Recall attack sau yêu cầu cuối (ngưỡng Youden)

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Proportional | 0,9782 ± 0,0012 | 0,9805 ± 0,0017 | 0,9711 ± 0,0055 | 0,9790 ± 0,0037 | 0,9801 ± 0,0031 |
| Spread | 0,9796 ± 0,0051 | 0,9792 ± 0,0034 | 0,9717 ± 0,0055 | 0,9759 ± 0,0057 | 0,9801 ± 0,0031 |
| Concentrated | 0,9745 ± 0,0053 | 0,9794 ± 0,0006 | 0,9790 ± 0,0005 | 0,9781 ± 0,0028 | 0,9801 ± 0,0031 |

## Macro-F1 ở ngưỡng 0

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Proportional | 0,9545 ± 0,0019 | 0,9482 ± 0,0091 | 0,9324 ± 0,0079 | 0,9470 ± 0,0085 | 0,9521 ± 0,0051 |
| Spread | 0,9600 ± 0,0032 | 0,9551 ± 0,0013 | 0,9447 ± 0,0081 | 0,9506 ± 0,0018 | 0,9521 ± 0,0051 |
| Concentrated | 0,9497 ± 0,0061 | 0,9479 ± 0,0073 | 0,9378 ± 0,0074 | 0,9478 ± 0,0068 | 0,9521 ± 0,0051 |

## FPR ở ngưỡng 0

| Họ | Model đơn | Shard Full | Shard Fixed | Utility Stop | Original (không xóa) |
|---|---:|---:|---:|---:|---:|
| Proportional | 0,0814 ± 0,0019 | 0,1013 ± 0,0231 | 0,1415 ± 0,0227 | 0,1029 ± 0,0225 | 0,0867 ± 0,0166 |
| Spread | 0,0783 ± 0,0035 | 0,0759 ± 0,0031 | 0,1043 ± 0,0236 | 0,0858 ± 0,0061 | 0,0867 ± 0,0166 |
| Concentrated | 0,0913 ± 0,0188 | 0,0949 ± 0,0214 | 0,1235 ± 0,0220 | 0,0949 ± 0,0208 | 0,0867 ± 0,0166 |

## Không phụ thuộc ngưỡng (trung bình)

| Họ | Mô hình | ROC-AUC | AP (normal) | AP (attack) | FPR @ recall 0,95 | FPR @ recall 0,99 |
|---|---:|---:|---:|---:|---:|---:|
| Proportional | Model đơn | 0,9826 | 0,9656 | 0,9923 | 0,0465 | 0,1325 |
| Proportional | Shard Full | 0,9793 | 0,9601 | 0,9903 | 0,0640 | 0,1369 |
| Proportional | Shard Fixed | 0,9773 | 0,9512 | 0,9911 | 0,0641 | 0,2063 |
| Proportional | Utility Stop | 0,9782 | 0,9557 | 0,9904 | 0,0658 | 0,1546 |
| Proportional | Original (không xóa) | 0,9823 | 0,9637 | 0,9925 | 0,0577 | 0,1383 |
| Spread | Model đơn | 0,9849 | 0,9696 | 0,9936 | 0,0426 | 0,0955 |
| Spread | Shard Full | 0,9842 | 0,9646 | 0,9939 | 0,0558 | 0,1102 |
| Spread | Shard Fixed | 0,9815 | 0,9540 | 0,9936 | 0,0561 | 0,2208 |
| Spread | Utility Stop | 0,9812 | 0,9494 | 0,9931 | 0,0588 | 0,2212 |
| Spread | Original (không xóa) | 0,9823 | 0,9637 | 0,9925 | 0,0577 | 0,1383 |
| Concentrated | Model đơn | 0,9824 | 0,9639 | 0,9926 | 0,0468 | 0,1448 |
| Concentrated | Shard Full | 0,9807 | 0,9584 | 0,9926 | 0,0588 | 0,1473 |
| Concentrated | Shard Fixed | 0,9810 | 0,9549 | 0,9932 | 0,0576 | 0,1823 |
| Concentrated | Utility Stop | 0,9812 | 0,9541 | 0,9932 | 0,0581 | 0,1788 |
| Concentrated | Original (không xóa) | 0,9823 | 0,9637 | 0,9925 | 0,0577 | 0,1383 |

## Chi phí dòng × vòng so với model đơn train lại sau mỗi yêu cầu (%)

| Họ | Shard Full | Shard Fixed | Utility Stop | Batch Full 2 | Batch Full 5 |
|---|---:|---:|---:|---:|---:|
| Proportional | 35,1 | 17,5 | 22,6 ± 4,4 | 19,6 | 13,3 |
| Spread | 24,8 | 12,4 | 13,5 ± 2,0 | 24,5 | 12,0 |
| Concentrated | 47,4 | 23,7 | 17,3 ± 9,2 | 18,9 | 8,7 |

## Độ trễ chờ gom lô

| Chính sách | Trung bình | Lớn nhất |
|---|---:|---:|
| Batch Full 2 | 1,00 | 1,85 |
| Batch Full 5 | 2,15 | 4,95 |

## Utility Stop

| Họ | Số vòng pha 1 TB / yêu cầu | Vòng dự phòng TB / chuỗi | Số bước kết thúc chưa đạt ok() (tổng 10 seed) |
|---|---:|---:|---:|
| Proportional | 12,06 | 27,7 | 24 |
| Spread | 8,76 | 27,1 | 3 |
| Concentrated | 7,39 | 0,0 | 2 |

## Chênh lệch ghép cặp (KTC bootstrap 95 % theo seed; Gộp = 30 chuỗi)

| Ứng viên − tham chiếu | Họ | Chỉ số | Trung bình | KTC 95 % | + / 0 / − |
|---|---:|---:|---:|---:|---:|
| Shard Full − Model đơn | Proportional | cal_macro_f1 | -0,0010 | [-0,0023; +0,0003] | 5/0/5 |
| Shard Full − Model đơn | Proportional | cal_fpr | +0,0099 | [+0,0061; +0,0131] | 9/0/1 |
| Shard Full − Model đơn | Proportional | cal_roc_auc | -0,0033 | [-0,0040; -0,0027] | 0/0/10 |
| Shard Full − Model đơn | Proportional | cal_ap_normal | -0,0054 | [-0,0073; -0,0036] | 0/0/10 |
| Shard Full − Model đơn | Proportional | cal_fpr_at_recall_95 | +0,0175 | [+0,0147; +0,0204] | 10/0/0 |
| Shard Full − Model đơn | Spread | cal_macro_f1 | -0,0025 | [-0,0054; +0,0002] | 3/0/7 |
| Shard Full − Model đơn | Spread | cal_fpr | +0,0063 | [+0,0012; +0,0113] | 8/0/2 |
| Shard Full − Model đơn | Spread | cal_roc_auc | -0,0007 | [-0,0013; -0,0001] | 3/0/7 |
| Shard Full − Model đơn | Spread | cal_ap_normal | -0,0050 | [-0,0061; -0,0039] | 0/0/10 |
| Shard Full − Model đơn | Spread | cal_fpr_at_recall_95 | +0,0132 | [+0,0114; +0,0154] | 10/0/0 |
| Shard Full − Model đơn | Concentrated | cal_macro_f1 | +0,0026 | [+0,0004; +0,0048] | 8/0/2 |
| Shard Full − Model đơn | Concentrated | cal_fpr | +0,0073 | [+0,0017; +0,0132] | 8/0/2 |
| Shard Full − Model đơn | Concentrated | cal_roc_auc | -0,0017 | [-0,0024; -0,0009] | 2/0/8 |
| Shard Full − Model đơn | Concentrated | cal_ap_normal | -0,0054 | [-0,0075; -0,0040] | 0/0/10 |
| Shard Full − Model đơn | Concentrated | cal_fpr_at_recall_95 | +0,0120 | [+0,0108; +0,0133] | 10/0/0 |
| Shard Full − Model đơn | Gộp | cal_macro_f1 | -0,0003 | [-0,0018; +0,0012] | 16/0/14 |
| Shard Full − Model đơn | Gộp | cal_fpr | +0,0078 | [+0,0049; +0,0106] | 25/0/5 |
| Shard Full − Model đơn | Gộp | cal_roc_auc | -0,0019 | [-0,0025; -0,0014] | 5/0/25 |
| Shard Full − Model đơn | Gộp | cal_ap_normal | -0,0053 | [-0,0063; -0,0044] | 0/0/30 |
| Shard Full − Model đơn | Gộp | cal_fpr_at_recall_95 | +0,0142 | [+0,0128; +0,0158] | 30/0/0 |
| Shard Fixed − Shard Full | Proportional | cal_macro_f1 | -0,0095 | [-0,0122; -0,0068] | 0/0/10 |
| Shard Fixed − Shard Full | Proportional | cal_fpr | -0,0008 | [-0,0041; +0,0034] | 3/0/7 |
| Shard Fixed − Shard Full | Proportional | cal_roc_auc | -0,0020 | [-0,0029; -0,0013] | 0/0/10 |
| Shard Fixed − Shard Full | Proportional | cal_ap_normal | -0,0090 | [-0,0119; -0,0066] | 0/0/10 |
| Shard Fixed − Shard Full | Proportional | cal_fpr_at_recall_95 | +0,0001 | [-0,0021; +0,0023] | 5/0/5 |
| Shard Fixed − Shard Full | Spread | cal_macro_f1 | -0,0072 | [-0,0104; -0,0043] | 0/0/10 |
| Shard Fixed − Shard Full | Spread | cal_fpr | -0,0018 | [-0,0056; +0,0016] | 4/0/6 |
| Shard Fixed − Shard Full | Spread | cal_roc_auc | -0,0027 | [-0,0033; -0,0020] | 0/0/10 |
| Shard Fixed − Shard Full | Spread | cal_ap_normal | -0,0105 | [-0,0139; -0,0075] | 0/0/10 |
| Shard Fixed − Shard Full | Spread | cal_fpr_at_recall_95 | +0,0003 | [-0,0003; +0,0010] | 5/2/3 |
| Shard Fixed − Shard Full | Concentrated | cal_macro_f1 | -0,0007 | [-0,0012; -0,0002] | 4/0/6 |
| Shard Fixed − Shard Full | Concentrated | cal_fpr | +0,0008 | [-0,0003; +0,0018] | 7/0/3 |
| Shard Fixed − Shard Full | Concentrated | cal_roc_auc | +0,0004 | [-0,0002; +0,0010] | 6/0/4 |
| Shard Fixed − Shard Full | Concentrated | cal_ap_normal | -0,0035 | [-0,0061; -0,0013] | 2/0/8 |
| Shard Fixed − Shard Full | Concentrated | cal_fpr_at_recall_95 | -0,0012 | [-0,0020; -0,0004] | 2/1/7 |
| Shard Fixed − Shard Full | Gộp | cal_macro_f1 | -0,0058 | [-0,0078; -0,0039] | 4/0/26 |
| Shard Fixed − Shard Full | Gộp | cal_fpr | -0,0006 | [-0,0024; +0,0012] | 14/0/16 |
| Shard Fixed − Shard Full | Gộp | cal_roc_auc | -0,0014 | [-0,0021; -0,0008] | 6/0/24 |
| Shard Fixed − Shard Full | Gộp | cal_ap_normal | -0,0077 | [-0,0097; -0,0058] | 2/0/28 |
| Shard Fixed − Shard Full | Gộp | cal_fpr_at_recall_95 | -0,0002 | [-0,0011; +0,0006] | 12/3/15 |
| Utility Stop − Shard Full | Proportional | cal_macro_f1 | -0,0015 | [-0,0032; -0,0001] | 0/6/4 |
| Utility Stop − Shard Full | Proportional | cal_fpr | -0,0002 | [-0,0026; +0,0021] | 2/6/2 |
| Utility Stop − Shard Full | Proportional | cal_roc_auc | -0,0011 | [-0,0029; +0,0000] | 1/6/3 |
| Utility Stop − Shard Full | Proportional | cal_ap_normal | -0,0044 | [-0,0104; -0,0003] | 0/6/4 |
| Utility Stop − Shard Full | Proportional | cal_fpr_at_recall_95 | +0,0018 | [-0,0006; +0,0058] | 3/6/1 |
| Utility Stop − Shard Full | Spread | cal_macro_f1 | -0,0048 | [-0,0073; -0,0027] | 0/0/10 |
| Utility Stop − Shard Full | Spread | cal_fpr | +0,0040 | [-0,0004; +0,0093] | 7/0/3 |
| Utility Stop − Shard Full | Spread | cal_roc_auc | -0,0030 | [-0,0048; -0,0014] | 1/0/9 |
| Utility Stop − Shard Full | Spread | cal_ap_normal | -0,0152 | [-0,0203; -0,0105] | 0/0/10 |
| Utility Stop − Shard Full | Spread | cal_fpr_at_recall_95 | +0,0030 | [-0,0018; +0,0083] | 8/0/2 |
| Utility Stop − Shard Full | Concentrated | cal_macro_f1 | -0,0014 | [-0,0030; -0,0003] | 1/2/7 |
| Utility Stop − Shard Full | Concentrated | cal_fpr | +0,0002 | [-0,0014; +0,0016] | 5/2/3 |
| Utility Stop − Shard Full | Concentrated | cal_roc_auc | +0,0005 | [-0,0001; +0,0011] | 5/2/3 |
| Utility Stop − Shard Full | Concentrated | cal_ap_normal | -0,0043 | [-0,0086; -0,0009] | 1/2/7 |
| Utility Stop − Shard Full | Concentrated | cal_fpr_at_recall_95 | -0,0007 | [-0,0015; -0,0000] | 2/4/4 |
| Utility Stop − Shard Full | Gộp | cal_macro_f1 | -0,0026 | [-0,0039; -0,0015] | 1/8/21 |
| Utility Stop − Shard Full | Gộp | cal_fpr | +0,0013 | [-0,0005; +0,0035] | 14/8/8 |
| Utility Stop − Shard Full | Gộp | cal_roc_auc | -0,0012 | [-0,0022; -0,0003] | 7/8/15 |
| Utility Stop − Shard Full | Gộp | cal_ap_normal | -0,0080 | [-0,0115; -0,0048] | 1/8/21 |
| Utility Stop − Shard Full | Gộp | cal_fpr_at_recall_95 | +0,0014 | [-0,0006; +0,0037] | 13/10/7 |
| Original (không xóa) − Model đơn | Proportional | cal_macro_f1 | +0,0019 | [+0,0008; +0,0031] | 9/0/1 |
| Original (không xóa) − Model đơn | Proportional | cal_fpr | +0,0002 | [-0,0036; +0,0053] | 5/0/5 |
| Original (không xóa) − Model đơn | Proportional | cal_roc_auc | -0,0004 | [-0,0010; +0,0002] | 5/0/5 |
| Original (không xóa) − Model đơn | Proportional | cal_ap_normal | -0,0018 | [-0,0033; -0,0005] | 3/0/7 |
| Original (không xóa) − Model đơn | Proportional | cal_fpr_at_recall_95 | +0,0112 | [+0,0089; +0,0131] | 10/0/0 |
| Original (không xóa) − Model đơn | Spread | cal_macro_f1 | -0,0025 | [-0,0047; -0,0003] | 3/0/7 |
| Original (không xóa) − Model đơn | Spread | cal_fpr | +0,0088 | [+0,0032; +0,0152] | 8/0/2 |
| Original (không xóa) − Model đơn | Spread | cal_roc_auc | -0,0026 | [-0,0034; -0,0019] | 0/0/10 |
| Original (không xóa) − Model đơn | Spread | cal_ap_normal | -0,0058 | [-0,0071; -0,0045] | 0/0/10 |
| Original (không xóa) − Model đơn | Spread | cal_fpr_at_recall_95 | +0,0151 | [+0,0127; +0,0177] | 10/0/0 |
| Original (không xóa) − Model đơn | Concentrated | cal_macro_f1 | +0,0043 | [+0,0022; +0,0065] | 9/0/1 |
| Original (không xóa) − Model đơn | Concentrated | cal_fpr | +0,0044 | [-0,0014; +0,0103] | 6/0/4 |
| Original (không xóa) − Model đơn | Concentrated | cal_roc_auc | -0,0001 | [-0,0007; +0,0005] | 5/0/5 |
| Original (không xóa) − Model đơn | Concentrated | cal_ap_normal | -0,0001 | [-0,0012; +0,0010] | 4/0/6 |
| Original (không xóa) − Model đơn | Concentrated | cal_fpr_at_recall_95 | +0,0109 | [+0,0100; +0,0118] | 10/0/0 |
| Original (không xóa) − Model đơn | Gộp | cal_macro_f1 | +0,0012 | [-0,0003; +0,0027] | 21/0/9 |
| Original (không xóa) − Model đơn | Gộp | cal_fpr | +0,0045 | [+0,0011; +0,0080] | 19/0/11 |
| Original (không xóa) − Model đơn | Gộp | cal_roc_auc | -0,0010 | [-0,0016; -0,0005] | 10/0/20 |
| Original (không xóa) − Model đơn | Gộp | cal_ap_normal | -0,0026 | [-0,0038; -0,0015] | 7/0/23 |
| Original (không xóa) − Model đơn | Gộp | cal_fpr_at_recall_95 | +0,0124 | [+0,0111; +0,0138] | 30/0/0 |

## Ghép cặp với v3 (cùng seed, cùng chuỗi)

| Họ | Mô hình | F1 z-score, ngưỡng 0 | FPR z-score, ngưỡng 0 | Recall z-score, ngưỡng 0 | F1 log1p, ngưỡng 0 | FPR log1p, ngưỡng 0 | F1 log1p, Youden | FPR log1p, Youden | Recall log1p, Youden |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Proportional | Model đơn | 0,8812 | 0,3202 | 0,9989 | 0,9545 | 0,0814 | 0,9534 | 0,0700 | 0,9782 |
| Proportional | Shard Full | 0,8803 | 0,3195 | 0,9978 | 0,9482 | 0,1013 | 0,9524 | 0,0798 | 0,9805 |
| Proportional | Shard Fixed | 0,8690 | 0,3220 | 0,9881 | 0,9324 | 0,1415 | 0,9430 | 0,0790 | 0,9711 |
| Proportional | Utility Stop | 0,8742 | 0,3206 | 0,9925 | 0,9470 | 0,1029 | 0,9509 | 0,0797 | 0,9790 |
| Proportional | Original (không xóa) | 0,8793 | 0,3184 | 0,9965 | 0,9521 | 0,0867 | 0,9553 | 0,0702 | 0,9801 |
| Spread | Model đơn | 0,8805 | 0,3211 | 0,9986 | 0,9600 | 0,0783 | 0,9577 | 0,0614 | 0,9796 |
| Spread | Shard Full | 0,8765 | 0,3141 | 0,9921 | 0,9551 | 0,0759 | 0,9552 | 0,0677 | 0,9792 |
| Spread | Shard Fixed | 0,8679 | 0,3211 | 0,9867 | 0,9447 | 0,1043 | 0,9480 | 0,0659 | 0,9717 |
| Spread | Utility Stop | 0,8762 | 0,3216 | 0,9948 | 0,9506 | 0,0858 | 0,9504 | 0,0717 | 0,9759 |
| Spread | Original (không xóa) | 0,8793 | 0,3184 | 0,9965 | 0,9521 | 0,0867 | 0,9553 | 0,0702 | 0,9801 |
| Concentrated | Model đơn | 0,8814 | 0,3193 | 0,9988 | 0,9497 | 0,0913 | 0,9510 | 0,0658 | 0,9745 |
| Concentrated | Shard Full | 0,8792 | 0,3180 | 0,9962 | 0,9479 | 0,0949 | 0,9536 | 0,0731 | 0,9794 |
| Concentrated | Shard Fixed | 0,8748 | 0,3185 | 0,9922 | 0,9378 | 0,1235 | 0,9529 | 0,0739 | 0,9790 |
| Concentrated | Utility Stop | 0,8771 | 0,3196 | 0,9948 | 0,9478 | 0,0949 | 0,9522 | 0,0732 | 0,9781 |
| Concentrated | Original (không xóa) | 0,8793 | 0,3184 | 0,9965 | 0,9521 | 0,0867 | 0,9553 | 0,0702 | 0,9801 |
