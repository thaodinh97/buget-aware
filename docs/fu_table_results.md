# Bảng FU: kết quả

**Protocol:** [fu_table_plan.md](fu_table_plan.md), chốt ngày 2026-11-22 trước lần chạy chính.

**Lần chạy:** 19:03–21:02 ngày 2026-11-22, một tiến trình, không chạy tiếp từ điểm dừng nào. 20/20 đơn vị (10 seed 76042–76051 × họ `spread`, `proportional`), 12 yêu cầu sample-level mỗi đơn vị.

**Số liệu:**
- Bảng sinh tự động: [results/fu_table/table.md](../results/fu_table/table.md).
- Số liệu thô: `results/fu_table/units/*/` và `table_models.csv`, `table_differences.csv`, `latency.csv`.

## Tính toàn vẹn
- `source_hashes_unchanged: true`. Lock ghi 4 tập dữ liệu: train, validation, calibration, test.
- Không có sự kiện nguồn nào (ngủ, Modern Standby, tắt máy) trong lúc chạy.
- Không có job nào khác chạy song song.
- F (thời gian full của shard lớn nhất) dao động 6,5–11,6 s, trung bình 8,1 s. Mức này chậm hơn đợt quét độ nhạy khoảng 10 %, vì màn hình bật suốt lần chạy. Mọi tỉ số dưới đây so các model **trong cùng đơn vị**, cách nhau vài giây, nên không bị ảnh hưởng.
- **Dữ liệu đã xóa (F):** trung bình 7.029 dòng mỗi đơn vị (2.687–18.507), tức khoảng 6 % trong 114.284 dòng train.
- **Tập test** được nạp lần đầu trong đề tài ở smoke 2 và lần chạy này. Từ đây **không chỉnh bất cứ thứ gì theo kết quả test.**

## Bảng tổng kết
Mỗi ô là trung bình trên 20 đơn vị. Khoảng tin cậy bootstrap 95 % có trong [table.md](../results/fu_table/table.md). Utility đo tại ngưỡng của từng model, chọn trên validation. "Retrain" là ensemble 4 shard train lại từ đầu trên D \ F.

| Mô hình | Trùng bit với retrain | Trùng dự đoán với retrain (test) | Macro-F1 (test) | FPR (test) | Recall attack (test) | ROC-AUC (test) | Thời gian xử lý / yêu cầu | p95 thời gian xử lý | p95 độ trễ FIFO, tải 0,2 F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original (trước khi xóa) | 0/20 | 0,9969 | 0,9654 | 0,0598 | 0,9869 | 0,9887 | – | – | – |
| Retrain từ đầu (chuẩn) | chuẩn | chuẩn | 0,9663 | 0,0581 | 0,9872 | 0,9888 | 15,96 s | 17,92 s | 175,8 s |
| Unlearn `shard_full` | **20/20** | 1,0000 | 0,9663 | 0,0581 | 0,9872 | 0,9888 | 4,88 s | 8,39 s | 51,5 s |
| Unlearn `shard_fixed` | 0/20 (trùng bit với retrain 10 vòng: 20/20) | 0,9939 | 0,9602 | 0,0604 | 0,9824 | 0,9866 | 2,46 s | 4,23 s | 19,7 s |
| *Tham chiếu:* retrain model đơn (không shard) | – | – | 0,9678 | 0,0462 | 0,9850 | 0,9897 | 15,36 s | 17,56 s | – |

**Trên calibration** (so được với C1/C2):

| Mô hình | Macro-F1 | FPR | Recall attack | ROC-AUC |
|---|---:|---:|---:|---:|
| Original | 0,9544 | 0,0728 | 0,9801 | 0,9824 |
| Retrain từ đầu = `shard_full` | 0,9551 | 0,0721 | 0,9805 | 0,9822 |
| `shard_fixed` | 0,9480 | 0,0741 | 0,9743 | 0,9792 |
| Retrain model đơn | 0,9557 | 0,0624 | 0,9779 | 0,9838 |

**Chi phí so với retrain**, tính theo đơn vị:

| | Thời gian | Dòng × vòng |
|---|---:|---:|
| `shard_full` | nhanh hơn 3,40× [3,12; 3,67] | 3,39× |
| `shard_fixed` | nhanh hơn 6,74× [6,19; 7,28] | 6,78× |

## Diễn giải
1. **Unlearn chính xác được xác nhận trên dữ liệu thật.**
   - `shard_full` trùng từng bit với retrain từ đầu ở 20/20 đơn vị, nên mọi chỉ số utility trùng tuyệt đối với retrain trên cả hai tập.
   - `shard_fixed` trùng từng bit với một retrain từ đầu có cùng số vòng (10) ở 20/20 đơn vị. Đó là unlearn chính xác so với lịch vòng của chính nó, nhưng không bằng model retrain 20 vòng.
2. **Ảnh hưởng của dữ liệu bị xóa lên hành vi model rất nhỏ.**
   - Original khác retrain rất ít: 99,95 % dự đoán trên F trùng nhau, MAE của P(attack) trên F chỉ 0,0016. Mọi chênh lệch utility giữa original và retrain đều có khoảng tin cậy chứa 0.
   - Vì vậy, các chỉ số hành vi **không thể** cho thấy "unlearn đã xóa ảnh hưởng", vì ngay từ đầu ảnh hưởng đã gần như không đo được. Đây là trường hợp tín hiệu thấp mà hướng dẫn triển khai đã cảnh báo.
   - Bằng chứng unlearn ở đây là **cấu trúc**: trùng từng bit với retrain. Không có bằng chứng hành vi nào ở đây.
3. **Khoảng cách tới retrain không phải thước đo mức "quên" trong bảng này.**
   - `shard_fixed` cách retrain **xa hơn** cả original: MAE trên F 0,0029 so với 0,0016; trùng dự đoán trên test 0,9939 so với 0,9969.
   - Lý do là shard được train lại ít vòng hơn, chưa hội tụ bằng. Không phải do còn sót dữ liệu đã xóa: `shard_fixed` không train trên F, và điều này được kiểm bằng so trùng bit.
   - Khi trình bày, cần tách hai việc: *đã xóa hay chưa* (trùng bit) và *utility mất bao nhiêu* (các cột utility).
4. **Cái giá của `shard_fixed`** so với retrain:

   | Chỉ số | Test | Calibration |
   |---|---:|---:|
   | Macro-F1 | −0,0061 [−0,0072; −0,0051] | −0,0071 [−0,0087; −0,0056] |
   | Recall attack | −0,0048 | −0,0062 |
   | ROC-AUC | −0,0022 | −0,0031 |
   | FPR | +0,0024 (khoảng tin cậy chứa 0) | +0,0019 (khoảng tin cậy chứa 0) |

   Mức giảm macro-F1 nằm trong biên −0,02 mà C1/C2 dùng. Đổi lại, `shard_fixed` nhanh hơn retrain 6,7 lần và nhanh hơn `shard_full` khoảng 2 lần. Đây chính là phương án hạ cấp mà DT dùng ở C1/C2.
5. **Cái giá của việc chia shard** (retrain model đơn so với retrain ensemble 4 shard):
   - Model đơn có FPR thấp hơn khoảng 1 điểm phần trăm: −0,0118 [−0,0156; −0,0080] trên test, −0,0097 trên calibration.
   - ROC-AUC của model đơn cao hơn 0,001–0,002; macro-F1 gần như bằng nhau.
   - Thời gian retrain như nhau (15,4 so với 16,0 s), vì tổng khối lượng tính toán bằng nhau.
   - Tóm lại: chia shard đổi khoảng 1 điểm phần trăm FPR lấy việc xóa chính xác nhanh hơn 3,4 lần.
6. **Chi phí và độ trễ:**
   - **Tỉ số thời gian theo sát tỉ số khối lượng tính toán** (3,40× so với 3,39× dòng × vòng), tức overhead nhỏ.
   - **Tỉ số này thấp hơn S = 4** vì yêu cầu hay rơi vào shard lớn: shard 2 nhận 99/240 yêu cầu. Với `proportional`, tỉ số là 2,76×; với `spread`, yêu cầu trải đều nên tỉ số là 4,01×.
   - **Ở tải 0,2 F, retrain không theo kịp:** p95 độ trễ FIFO là 176 s, so với deadline 1,5 F khoảng 12 s ở C1/C2.
   - **Ngay cả `shard_full` cũng dồn hàng** (p95 51,5 s); chỉ `shard_fixed` xuống được 19,7 s. Ở tải 1,0 F, ba con số là 131 / 23 / 6,9 s.
   - Điều này giải thích vì sao ở C1/C2 lợi thế đến từ việc hạ cấp theo deadline khi quá tải ([dt_sensitivity_results.md](dt_sensitivity_results.md)).
7. **Test và calibration cho cùng kết luận.**
   - Trên test, utility tuyệt đối cao hơn: macro-F1 khoảng 0,966 so với 0,955, FPR khoảng 0,058 so với 0,072.
   - Mọi so sánh tương đối (trùng bit, chênh với retrain, chi phí của shard) có cùng chiều và cùng độ lớn trên hai tập. Kết luận vì vậy không phải là sản phẩm của việc đã nhìn calibration nhiều lần trong các thí nghiệm trước.

## Không phải luận điểm
- Không đo quyền riêng tư (MIA). Bảng không cho thấy model unlearn "không phân biệt được" với retrain theo nghĩa thống kê. Điều được cho thấy là nó **trùng từng bit** với retrain (`shard_full`), hoặc với retrain cùng số vòng (`shard_fixed`).
- Độ trễ FIFO không có gom lô và không có DT. Độ trễ khi có DT là kết quả của C1/C2.
- Thời gian là của máy này (laptop, 2 luồng, màn hình bật). Dòng × vòng là thước đo không phụ thuộc phần cứng, và cho cùng tỉ số.
- Model đơn chỉ là tham chiếu chi phí của việc chia shard, không phải một phương pháp unlearn.
- Kết quả thuộc phạm vi 2 họ chuỗi `spread` và `proportional`, như các thí nghiệm DT.

## Sai lệch so với protocol
Không có. Thay đổi duy nhất là đánh giá trên cả hai tập. Thay đổi này được quyết định trước khi chốt, sau smoke 1, và đã ghi trong mục "Lịch sử bản nháp" của protocol.

## Bổ sung sau lần chạy (2026-11-29): chỉ số không phụ thuộc ngưỡng
**Lý do:**
- Bảng chính có ROC-AUC nhưng chưa có average precision (AP).
- Bảng chính cũng chưa tách được phần FPR giảm (so với 0,27–0,32 của shard v2/v3 và của giai đoạn FU xấp xỉ) là nhờ `log1p` hay nhờ chọn ngưỡng.

**Cách làm:**
- Script: [scripts/fu_table_ap/run_fu_table_ap.py](../scripts/fu_table_ap/run_fu_table_ap.py).
- Lần chạy gốc không lưu margin. Vì vậy script dựng lại model cuối của 6 hàng ở 20 đơn vị, với cùng code, config, seed và chuỗi yêu cầu.
- Kiểm tra trước khi dùng:
  - mỗi model chỉ được dùng khi hash trọng số trùng `models.csv`: trùng 120/120;
  - ngưỡng và mọi chỉ số đã lưu đều tái lập được, lệch tối đa 8,9·10⁻¹⁶.
- Chỉ số thêm:
  - AP khi lớp dương là attack, và AP khi lớp dương là normal;
  - FPR tại recall attack 0,95 và 0,99: ngưỡng lớn nhất còn đạt recall đó, như `fpr_threshold_check.py`.
- **Phạm vi:**
  - ngoài protocol, chỉ mô tả;
  - đọc trên đúng các tập mà lần chạy đã đánh giá;
  - không tính giờ, không ghi vào `results/fu_table/`;
  - không chỉnh gì theo kết quả.
- **Kết quả:** [results/fu_table_ap/report.md](../results/fu_table_ap/report.md), có khoảng tin cậy bootstrap 95 % và chênh lệch ghép cặp. Cùng thư mục có `summary.csv`, `differences.csv` và `units/`.

Mỗi ô là trung bình trên 20 đơn vị. AP của một bộ phân loại ngẫu nhiên bằng tỉ lệ của lớp dương:
- AP(normal): 0,212 trên test, 0,226 trên calibration;
- AP(attack): 0,788 trên test, 0,774 trên calibration.

| Mô hình | Tập | ROC-AUC | AP (normal) | AP (attack) | FPR @ recall 0,95 | FPR @ recall 0,99 | FPR @ ngưỡng 0 | FPR @ Youden |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | test | 0,9887 | 0,9716 | 0,9945 | 0,039 | 0,099 | 0,075 | 0,060 |
| Retrain = `shard_full` | test | 0,9888 | 0,9722 | 0,9945 | 0,038 | 0,093 | 0,081 | 0,058 |
| `shard_fixed` | test | 0,9866 | 0,9624 | 0,9948 | 0,042 | 0,199 | 0,124 | 0,060 |
| Retrain model đơn | test | 0,9897 | 0,9765 | 0,9944 | 0,021 | 0,075 | 0,078 | 0,046 |
| Original | calibration | 0,9824 | 0,9631 | 0,9929 | 0,059 | 0,118 | 0,086 | 0,073 |
| Retrain = `shard_full` | calibration | 0,9822 | 0,9633 | 0,9927 | 0,058 | 0,116 | 0,092 | 0,072 |
| `shard_fixed` | calibration | 0,9792 | 0,9517 | 0,9923 | 0,059 | 0,204 | 0,130 | 0,074 |
| Retrain model đơn | calibration | 0,9838 | 0,9681 | 0,9928 | 0,045 | 0,102 | 0,090 | 0,062 |

**Đặt cạnh detector cũ.** Số z-score lấy từ [fpr_threshold_results.md](fpr_threshold_results.md): S = 4, calibration, 5 seed 50042–50046, ghép cặp theo seed với cột `log1p` cùng nguồn. Cột cuối là bảng FU này: seed khác, không ghép cặp.

| | z-score (dữ liệu của v2/v3) | `log1p`, cùng seed | `log1p`, bảng FU (original) |
|---|---:|---:|---:|
| ROC-AUC | 0,952 | 0,982 | 0,982 |
| FPR @ recall 0,95 | 0,300 | 0,059 | 0,059 |
| FPR @ recall 0,99 | 0,318 | 0,122 | 0,118 |
| FPR @ ngưỡng 0 (recall) | 0,318 (0,999) | 0,084 (0,982) | 0,086 (0,983) |
| FPR @ Youden (recall) | 0,067 (0,859) | 0,071 (0,979) | 0,073 (0,980) |

**Đọc kết quả:**
1. **FPR 32 % là vấn đề của tiền xử lý, không phải của unlearn.**
   - Với z-score, muốn recall 0,95 thì phải chịu FPR 0,30: đường ROC có một "vách".
   - Với `log1p`, cùng mức recall chỉ cần FPR 0,06 trên calibration và 0,04 trên test.
   - Phần lớn mức giảm từ 0,32 đến từ `log1p`: FPR tại ngưỡng 0 còn 0,086 trên calibration và 0,075 trên test.
   - Ngưỡng Youden hạ thêm 0,01–0,02, và giữ recall khoảng 0,98. Với z-score, Youden cũng đạt FPR 0,067 nhưng recall chỉ còn 0,86.
2. **AP(attack) không phân biệt được các model.**
   - Attack chiếm 77–79 % số dòng, nên AP(attack) gần như bão hòa: detector z-score với FPR 0,32 vẫn đạt 0,982.
   - Trên test, `shard_fixed` có AP(attack) cao hơn retrain (+0,0003 [−0,0000; +0,0006]), dù thấp hơn ở mọi chỉ số khác.
   - Nên báo AP(normal) và FPR tại recall cố định.
3. **Unlearn chính xác giữ nguyên mọi chỉ số.**
   - `shard_full` trùng retrain ở mọi cột, vì trùng từng bit.
   - Original so với retrain: mọi chênh lệch không phụ thuộc ngưỡng có khoảng tin cậy chứa 0. Kết quả này cùng hướng với diễn giải 2 ở trên.
4. **Cái giá của `shard_fixed` lộ rõ hơn khi không chọn lại ngưỡng, hoặc ở recall cao.**
   - Tại ngưỡng Youden chọn lại, FPR gần bằng retrain: 0,060 so với 0,058 trên test. Macro-F1 kém 0,006.
   - Tại ngưỡng 0:
     - FPR 0,124 so với 0,081 trên test, và 0,130 so với 0,092 trên calibration;
     - macro-F1 kém 0,016 trên test (0,9445 so với 0,9607).
     - Model train thiếu vòng có margin bị lệch, và việc chọn lại ngưỡng sau mỗi thao tác bù được phần lớn.
   - Không phụ thuộc ngưỡng, trên test:
     - AP(normal) −0,010 [−0,012; −0,008];
     - ROC-AUC −0,002;
     - FPR tại recall 0,99 tăng gấp đôi: 0,199 so với 0,093, chênh +0,106 [+0,088; +0,123]. Calibration cùng chiều.
   - **Hệ quả:** biên −0,02 macro-F1 của C1/C2 đo tại ngưỡng chọn lại, nên không thấy phần này. Nếu triển khai cần recall 0,99, mỗi lần hạ xuống `shard_fixed` tốn khoảng 10 điểm phần trăm FPR ở shard đó.
5. **Cái giá của việc chia shard nhìn theo ranking:**
   - Model đơn có FPR tại recall 0,95 thấp hơn ensemble: 0,021 so với 0,038 trên test, 0,045 so với 0,058 trên calibration.
   - AP(normal) của model đơn cao hơn 0,004–0,005.
   - Kết quả này cùng chiều với mức chênh khoảng 1 điểm phần trăm FPR ở diễn giải 5.

**Giới hạn:**
- FPR tại recall 0,99 là chỉ số ở đuôi, dao động mạnh: khoảng tin cậy rộng gấp 5–10 lần so với FPR tại recall 0,95.
  - Ở model đơn, original thấp hơn retrain 0,014–0,018, với khoảng tin cậy không chứa 0. Ở ensemble thì khoảng tin cậy chứa 0.
  - Không diễn giải thêm.
- Bảng đặt cạnh z-score không ghép cặp với bảng FU (seed khác, trạng thái sau `fit`). Phép so ghép cặp là hai cột đầu.
- Tập test được đọc lại để tính chỉ số trên đúng các model đã đánh giá. Không có gì được chọn hay chỉnh theo kết quả này.
