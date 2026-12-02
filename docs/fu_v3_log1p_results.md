# Mục 4.1 trên pipeline `log1p`: kết quả

**Protocol:** [fu_v3_log1p_plan.md](fu_v3_log1p_plan.md), chốt ngày 2026-11-29 trước lần chạy chính.

**Lần chạy:** 19:29:50–20:57:27 ngày 2026-11-29.
- Ba tiến trình con chạy song song, mỗi họ một tiến trình. Không chạy tiếp từ điểm dừng nào.
- 30/30 chuỗi (10 seed 60042–60051 × 3 họ). Mỗi (họ, seed) mất 7,1–8,8 phút.

**Số liệu:**
- Bảng sinh tự động: [results/fu_v3_log1p/tables.md](../results/fu_v3_log1p/tables.md).
- Bảng LaTeX: [results/fu_v3_log1p/chapter4_fu.tex](../results/fu_v3_log1p/chapter4_fu.tex).
- Số liệu thô: `results/fu_v3_log1p/stream_*/steps.csv`, `exactness.csv`, cùng `final_states.csv`, `costs.csv`, `differences.csv`, `paired_v3.csv`, `trajectory.csv`.

## Tính toàn vẹn
- `source_hashes_unchanged: true`. Lock ghi 29 file nguồn (gồm protocol) và nội dung dữ liệu train, validation, calibration. **Tập test không được mở.**
- Mỗi tiến trình con dựng lại chuỗi và so với `results/shard_v3/stream_<họ>/stream.json` (S = 4) ở từng yêu cầu: trùng cả ba họ.
- **Unlearn chính xác:**
  - 0 trạng thái sai lệch dữ liệu: 600 trạng thái cho mỗi chính sách xử lý ngay, 240 cho `batch_full_2`, 120 cho `batch_full_5`.
  - 30/30 ensemble cuối trùng bit với retrain cùng lịch vòng ở mọi chính sách.
  - 30/30 chuỗi gom lô trùng bit với `shard_full`.
- **Chi phí** của `shard_full`, `shard_fixed`, `batch_full_2`, `batch_full_5` bằng đúng v3 ở từng seed (`deterministic_costs_equal_v3: true`).
- **Độ trễ gom lô** trùng v3.
- **Ghép cặp:** cột z-score trong bảng ghép cặp trùng từng số với bảng macro-F1 và FPR mục 4.1 cũ của khóa luận.
- **Nguồn điện:** máy vào Modern Standby (tắt màn hình) lúc 20:33:30. Các seed sau đó vẫn hoàn thành với nhịp 7–8 phút như trước. Không chỉ số nào phụ thuộc thời gian thực, nên kết quả không bị ảnh hưởng.
- **Sai lệch so với protocol:** không có.

Mọi kỳ vọng nêu trước trong protocol đều đạt. Mức chất lượng nằm gần mức định hướng: macro-F1 khoảng 0,952–0,955 và FPR khoảng 0,068–0,080 cho `shard_full`, so với 0,955 và 0,07 của bảng FU.

## Kết quả chính (calibration, ngưỡng Youden, sau yêu cầu thứ 20)
Mỗi ô là trung bình ± độ lệch chuẩn mẫu trên 10 seed.

| Họ | Chỉ số | Model đơn | Shard Full | Shard Fixed | Utility Stop |
|---|---|---:|---:|---:|---:|
| Proportional | Macro-F1 | 0,9534 ± 0,0012 | 0,9524 ± 0,0016 | 0,9430 ± 0,0039 | 0,9509 ± 0,0031 |
| Spread | Macro-F1 | 0,9577 ± 0,0039 | 0,9552 ± 0,0023 | 0,9480 ± 0,0049 | 0,9504 ± 0,0047 |
| Concentrated | Macro-F1 | 0,9510 ± 0,0029 | 0,9536 ± 0,0013 | 0,9529 ± 0,0009 | 0,9522 ± 0,0022 |
| Proportional | FPR | 0,0700 ± 0,0037 | 0,0798 ± 0,0035 | 0,0790 ± 0,0060 | 0,0797 ± 0,0047 |
| Spread | FPR | 0,0614 ± 0,0080 | 0,0677 ± 0,0040 | 0,0659 ± 0,0033 | 0,0717 ± 0,0079 |
| Concentrated | FPR | 0,0658 ± 0,0091 | 0,0731 ± 0,0034 | 0,0739 ± 0,0022 | 0,0732 ± 0,0042 |

Recall attack nằm trong khoảng 0,971–0,981. Chỉ số không phụ thuộc ngưỡng, chi phí và độ trễ nằm trong [tables.md](../results/fu_v3_log1p/tables.md).

## Diễn giải

### 1. FPR 32 % của mục 4.1 cũ do tiền xử lý
So cùng seed, cùng chuỗi:
- FPR của mọi mô hình giảm từ 0,314–0,322 (z-score, ngưỡng 0) xuống 0,076–0,142 (log1p, ngưỡng 0), rồi xuống 0,061–0,080 (log1p, ngưỡng Youden).
- Macro-F1 tăng từ 0,868–0,881 lên 0,943–0,958.
- Đổi lại, recall attack giảm từ khoảng 0,99–1,00 xuống khoảng 0,97–0,98.

Điều này khớp với [fpr_threshold_results.md](fpr_threshold_results.md): nguyên nhân là cách chuẩn hóa feature số, không phải unlearn.

### 2. Q1: Shard Full so với model đơn
Chênh lệch ghép cặp (Shard Full − model đơn), gộp 30 chuỗi, KTC bootstrap 95 %:
- **Macro-F1:** −0,0003 [−0,0018; +0,0012]. Theo họ: −0,0010 (Proportional), −0,0025 (Spread), +0,0026 (Concentrated). Không có khác biệt nhất quán.
- **FPR:** +0,0078 [+0,0049; +0,0106]; dương ở 25/30 chuỗi.
- **AP (normal):** −0,0053; âm ở 30/30 chuỗi.
- **FPR tại recall 0,95:** +0,0142; dương ở 30/30 chuỗi.

Ensemble 4 shard cảnh báo sai nhiều hơn model đơn khoảng 0,8 điểm phần trăm ở ngưỡng vận hành. Khoảng cách này có từ trước khi xóa:
- Ensemble gốc (chưa xóa) có FPR tại recall 0,95 là 0,0577.
- Shard Full sau 20 yêu cầu có 0,056–0,064.
- Model đơn có 0,043–0,047.

Đây là chi phí của việc chia shard, không phải của việc xóa. Bảng FU (seed khác, 12 yêu cầu) cũng thấy khoảng cách này: FPR 0,0721 so với 0,0624.

### 3. Shard Fixed: ngưỡng chọn lại bù được FPR, không bù được recall
- Shard Fixed − Shard Full (gộp): macro-F1 −0,0058 [−0,0078; −0,0039]; FPR −0,0006 [−0,0024; +0,0012].
- **Ở ngưỡng 0**, mô hình 10 vòng có FPR 0,104–0,142, cao hơn rõ so với Shard Full (0,076–0,101). Ngưỡng Youden đưa FPR về ngang Shard Full.
- Phần mất mát chuyển sang recall: 0,971 so với 0,98 ở Proportional và Spread.
- Ở Concentrated chỉ shard lớn nhất bị train lại, nên Shard Fixed gần như không khác Shard Full: macro-F1 −0,0007.

### 4. Utility Stop: hành vi đổi theo pipeline dù `ok()` giữ nguyên
Chi phí của Utility Stop (% so với model đơn):

| Họ | v3 z-score | log1p |
|---|---:|---:|
| Proportional | 18,5 ± 2,4 | 22,6 ± 4,4 |
| Spread | 7,9 ± 3,0 | 13,5 ± 2,0 |
| Concentrated | 3,3 ± 2,5 | 17,3 ± 9,2 |

Hành vi theo yêu cầu, cùng seed và cùng chuỗi (200 yêu cầu mỗi họ). Số vòng pha 1 của v3 được suy bằng `delta_rounds − fallback_rounds`; trên dữ liệu mới, phép suy này trùng cột `phase1_rounds` ở mọi dòng.

| Họ | Pipeline | Số vòng pha 1 TB | Tỷ lệ đạt `ok()` sau 1 vòng | Tỷ lệ chạy đủ 20 vòng | Vòng dự phòng / chuỗi | Bước kết thúc chưa đạt `ok()` |
|---|---|---:|---:|---:|---:|---:|
| Proportional | z-score | 9,51 | 0,07 | 0,10 | 16,1 | 5 |
| Proportional | log1p | 12,06 | 0,01 | 0,25 | 27,7 | 24 |
| Spread | z-score | 5,08 | 0,38 | 0,06 | 9,7 | 2 |
| Spread | log1p | 8,76 | 0,04 | 0,12 | 27,1 | 3 |
| Concentrated | z-score | 1,41 | 0,87 | 0,00 | 0,0 | 0 |
| Concentrated | log1p | 7,39 | 0,00 | 0,03 | 0,0 | 2 |

- Trên pipeline z-score, 87 % yêu cầu của Concentrated đạt `ok()` ngay sau vòng đầu. Con số 3,3 % của mục 4.1 cũ đến từ đó.
- Trên log1p, không yêu cầu nào đạt sau vòng đầu.
- `ok()` đo macro-F1 và FPR ở ngưỡng 0, sai số 0,005. Ở ngưỡng đó, mô hình log1p nhạy với số vòng hơn: FPR ở ngưỡng 0 của Shard Fixed cao hơn Shard Full 0,03–0,04. Thí nghiệm này không tách riêng cơ chế, nên đây chỉ là mô tả.
- Concentrated có độ lệch chuẩn lớn (9,2), vì số vòng pha 1 thay đổi mạnh theo seed.
- Không có vòng dự phòng ở Concentrated: chỉ shard lớn nhất bị train lại, các shard khác đã đủ 20 vòng từ đầu.
- **Chất lượng:** Utility Stop − Shard Full (gộp) có macro-F1 −0,0026 [−0,0039; −0,0015] và FPR +0,0013 [−0,0005; +0,0035]. Ở 6/10 chuỗi Proportional, Utility Stop cho cùng macro-F1, ROC-AUC và ngưỡng với Shard Full. Ở 5 trong số đó, bước cuối kết thúc với `ok()` chưa đạt sau khi dự phòng đã hết shard dưới 20 vòng, tức mọi shard đã đủ 20 vòng như Shard Full. Như vậy với eps 0,005 ở ngưỡng 0, `ok()` có thể không đạt được dù đã dùng toàn bộ ngân sách vòng.
- **Hạn chế:** `ok()` điều khiển bằng chất lượng ở ngưỡng 0, còn chất lượng báo cáo dùng ngưỡng Youden. Đây là lựa chọn của người dùng (giữ nguyên định nghĩa). Một biến thể đo `ok()` ở ngưỡng Youden chưa được chạy.

### 5. Chi phí và gom lô
Không đổi so với v3: chi phí là hàm tất định của chuỗi. Kết luận về Q2 và Q3 trong mục 4.1 cũ giữ nguyên:
- Concentrated: 47,4 % (Shard Full), 18,9 % (Batch Full 2), 8,7 % (Batch Full 5).
- Spread: Batch Full 2 gần bằng Shard Full (24,5 % so với 24,8 %).

## Hình 12 yêu cầu của mục 4.1
- Hình lấy từ bảng FU ([fu_table_results.md](fu_table_results.md)): seed 76042–76051, chuỗi 12 yêu cầu riêng, họ `spread` và `proportional`.
- Sau lần chạy này, hình và các bảng của mục 4.1 dùng **cùng pipeline** (log1p, ngưỡng Youden, calibration). Chúng chỉ khác seed và chuỗi.
- Các mức số liệu khớp nhau:
  - Shard Full sau 12 yêu cầu (bảng FU): macro-F1 0,9551, FPR 0,0721.
  - Shard Full sau 20 yêu cầu (lần chạy này): macro-F1 0,9524–0,9552, FPR 0,0677–0,0798.
- Văn bản của chương chỉ cần ghi rõ đó là một thí nghiệm riêng.

## Không phải luận điểm
- Không phải xác nhận độc lập của v3: seed và chuỗi được dùng lại để ghép cặp.
- Mọi kết quả là mô tả, không có kiểm định giả thuyết.
- Protocol viết sau khi đã thấy kết quả log1p của bảng FU, của DT và kết quả z-score của v3.
- Không đo quyền riêng tư (MIA).
