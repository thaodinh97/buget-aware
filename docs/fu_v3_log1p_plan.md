# Mục 4.1 trên pipeline `log1p`: chạy lại thiết kế shard v3 với ngưỡng Youden

**Trạng thái: CHỐT ngày 2026-11-29, trước lần chạy chính.** Runner ghi hash (sau khi đổi CRLF thành LF) của tài liệu này, config và mã nguồn vào `results/fu_v3_log1p/protocol_lock.json` trước lần fit đầu tiên.

## Lý do
- Các bảng chất lượng của mục 4.1 trong khóa luận (Macro-F1, FPR sau yêu cầu thứ 20) lấy từ shard v3 ([shard_v3_results.md](shard_v3_results.md)): dữ liệu chỉ chuẩn hóa z-score, ngưỡng mặc định (margin 0). FPR ở đó khoảng 0,32.
- Nguyên nhân đã được xác định ở [fpr_threshold_results.md](fpr_threshold_results.md): FPR cao do cách chuẩn hóa feature số, không phải do unlearn hay do chia shard. Thêm `log1p` (cùng split, cùng thứ tự dòng) hạ FPR ở ngưỡng mặc định từ 0,318 xuống 0,084 (S = 4).
- Phần còn lại của chương (hình 12 yêu cầu lấy từ [fu_table_results.md](fu_table_results.md), toàn bộ phần DT) đã dùng `log1p` và ngưỡng Youden chọn lại trên validation. Chương vì vậy đang trộn hai pipeline.
- **Quyết định của người dùng ngày 2026-11-29:** chạy lại mục 4.1 trên pipeline hiện tại; giữ nguyên điều kiện dừng `ok()` của `utility_stop`.

## Giữ nguyên so với v3
- **Seed huấn luyện 60042–60051.** Đây là seed của v3, được dùng lại **có chủ ý** để mọi chuỗi ghép cặp được với v3. Vì vậy lần chạy này không phải một xác nhận độc lập mới của v3.
- **Partition:** seed 42, Dirichlet 0,5, 20 client (số dòng mỗi client như `EXPECTED_CLIENT_ROWS`).
- **Gán client vào shard:** `assign(4, 20)` của v2/v3 (seed 7).
- **Chuỗi:** `STREAM` của `stream_v3.py` (K = 20, giới hạn 50 % mỗi client, kích thước log-normal, đến theo Poisson tốc độ 1), ba họ `proportional`, `spread`, `concentrated`.
  - Runner dựng lại chuỗi và **dừng** nếu bất kỳ yêu cầu nào (bước, thời điểm, client, shard, số dòng, hash các dòng bị xóa) khác `results/shard_v3/stream_<họ>/stream.json` với S = 4.
- **Cấu hình huấn luyện `standard`:** Adam lr 1e-2, R_base = 20, 2 local epoch, batch 512; `shard_fixed` 10 vòng.
- **Chính sách:** `none`, `shard_full`, `shard_fixed`, `utility_stop`, `batch_full_2`, `batch_full_5`, với đúng mã của `src/fu/shard_exact.py` và vòng lặp của `run_shard_stream_v3.py`.
  - `utility_stop` giữ nguyên định nghĩa: train lại từng vòng tới khi `ok()` đạt, tối đa R_base, rồi huấn luyện dự phòng. `ok()` so macro-F1 và FPR trên validation **ở ngưỡng margin 0** với trạng thái sau `fit`, sai số eps như cũ.
- **Model đơn tham chiếu:** một shard chứa cả 20 client, train lại từ đầu trên dữ liệu còn lại ở các bước 5, 10, 15, 20.
- **Kiểm tra unlearn chính xác:** `verify_exact` sau mỗi thao tác, `verify_bit_exact` ở trạng thái cuối, và so trùng bit giữa `batch_full_W` với `shard_full` ở trạng thái cuối.

## Thay đổi so với v3
1. **Dữ liệu:** `data/processed/connected_v3_auxfit_log1p_seed42` (`numeric_transform` = `append_log1p`). Cùng split, cùng thứ tự dòng và nhãn với bản z-score (đã kiểm `row_id`, `group_id`, `y` của train, validation, calibration).
2. **Ngưỡng:** mọi trạng thái được đánh giá dùng ngưỡng chọn bằng quy tắc Youden trên validation, từ chính model đang phục vụ (`fpr_threshold_check.choose`). Ngưỡng là hàm tất định của trạng thái model, nên tương đương chọn lại sau mỗi thao tác, như C1/C2 và bảng FU. Chỉ số ở ngưỡng 0 vẫn được ghi để đối chiếu.
3. **Phạm vi thu gọn theo chương:** chỉ S = 4; bỏ `drop_backfill` và họ `poisson_zipf` (chương không dùng). Bỏ `client_f1_*`.
4. **Chỉ số thêm (calibration):** ROC-AUC, AP khi lớp dương là normal và khi lớp dương là attack, FPR tại recall attack 0,95 và 0,99 (ngưỡng lớn nhất còn đạt recall đó).
5. **Chạy song song:** mỗi họ một tiến trình, 2 luồng (máy có 16 luồng logic). Không chỉ số nào được báo cáo dựa trên thời gian thực; quyết định của `utility_stop` không phụ thuộc thời gian.

## Tập dữ liệu
Chỉ nạp train, validation, calibration. **Tập test không được mở** (đã dùng một lần cho bảng FU ngày 2026-11-22). Validation dùng để chọn ngưỡng và cho `ok()`; mọi chỉ số báo cáo đo trên calibration.

## Đầu ra (tương ứng các bảng của mục 4.1)
`scripts/fu_v3_log1p/make_tables.py` sinh `tables.md`, `chapter4_fu.tex` và các CSV:
| Bảng | Nội dung |
|---|---|
| Đối chiếu mô hình | Số trạng thái được kiểm tra, số trạng thái sai lệch dữ liệu, số ensemble cuối trùng bit với retrain cùng lịch vòng, số chuỗi gom lô trùng bit với `shard_full` |
| Macro-F1, FPR | Sau yêu cầu thứ 20 (gom lô: sau cửa sổ cuối), ngưỡng Youden; trung bình ± độ lệch chuẩn mẫu (n − 1) trên 10 seed, theo họ; model đơn, `shard_full`, `shard_fixed`, `utility_stop` |
| Không phụ thuộc ngưỡng | ROC-AUC, AP (normal), FPR tại recall 0,95, cùng các model |
| Chi phí | C / C_single (%), C_single = R_base · Σ_k \|D_k\| như chương; trung bình ± độ lệch chuẩn khi thay đổi theo seed |
| Độ trễ gom lô | Trung bình và lớn nhất của độ trễ chờ |
| Ghép cặp với v3 | Cùng seed, cùng chuỗi: macro-F1 và FPR của v3 (z-score, ngưỡng 0) đặt cạnh bản `log1p` (ngưỡng Youden và ngưỡng 0) |
| Chênh lệch ghép cặp | `shard_full` − model đơn; `shard_fixed` − `shard_full`; `utility_stop` − `shard_full`; macro-F1 và FPR, khoảng tin cậy bootstrap percentile 95 % theo seed (10.000 lần, seed 1) |
| Diễn biến | Macro-F1 và FPR trung bình theo bước, cho từng chính sách xử lý ngay |

## Thống kê và kỳ vọng nêu trước
- Chỉ mô tả, **không có gate, không kiểm định giả thuyết.** Biên −0,01 macro-F1 của v3 chỉ để đặt cạnh tham khảo.
- Kỳ vọng:
  - **Unlearn chính xác:** 0 trạng thái sai lệch; 30/30 ensemble cuối trùng bit với retrain cùng lịch vòng ở mọi chính sách; 30/30 chuỗi gom lô trùng bit với `shard_full`. Nếu không, đó là lỗi: báo cáo nguyên trạng.
  - **Chi phí của `shard_full`, `shard_fixed`, `batch_full_2`, `batch_full_5`** là hàm tất định của chuỗi và kích thước shard, nên phải **bằng đúng** v3 ở từng seed. `make_tables.py` kiểm tra điều này. Chi phí của `utility_stop` sẽ thay đổi vì `ok()` đọc chất lượng trên validation; không dự đoán chiều.
  - **Độ trễ gom lô** giống v3, vì thời điểm đến không đổi.
  - **Mức chất lượng**, chỉ để định hướng: bảng FU (seed khác, 12 yêu cầu, chỉ `spread` và `proportional`) cho macro-F1 khoảng 0,955 và FPR khoảng 0,07 trên calibration.

## Điều kiện chạy
- **Smoke trước:** `configs/fu_v3_log1p_smoke.json` (cấu hình huấn luyện `smoke`, seed 7, họ `spread`; không phải bằng chứng) và `tests/test_fu_v3_log1p.py`. Sau smoke chỉ được sửa lỗi không làm đổi định nghĩa ở trên; mọi thay đổi ghi vào "Lịch sử bản nháp".
- **Chạy tiếp:** `--resume` chỉ chấp nhận cùng config và mã nguồn; seed đã xong được bỏ qua. Một seed chỉ được ghi ra đĩa khi đã xong toàn bộ.
- **Ước tính:** khoảng 5 phút mỗi (họ, seed) trên máy chạy v3, tức khoảng 1 giờ nếu ba họ chạy song song; máy này có thể chậm hơn.

## Không phải luận điểm
- Không phải xác nhận độc lập của v3: seed và chuỗi được dùng lại để ghép cặp.
- Protocol được viết sau khi đã thấy kết quả `log1p` của bảng FU và DT, và kết quả z-score của v3. Mọi kết quả là mô tả.
- Không đo quyền riêng tư (MIA).
- Thời gian (giây) được ghi nhưng không báo cáo: các tiến trình chạy song song.

## Lịch sử bản nháp
- **2026-11-29:** bản đầu.
- **2026-11-29, trước smoke:** `tests/test_fu_v3_log1p.py` đạt (dữ liệu tổng hợp: mọi chính sách chính xác ở mọi thao tác, trùng bit ở trạng thái cuối, gom lô trùng `shard_full`; ngưỡng và chỉ số trùng pipeline của bảng FU trên cùng model; công thức chi phí).
- **2026-11-29, smoke** (`results/fu_v3_log1p_smoke`, cấu hình huấn luyện `smoke`, seed 7, `spread`; không phải bằng chứng): đạt.
  - Chuỗi dựng lại trùng `results/shard_v3/stream_spread/stream.json` từng yêu cầu.
  - 0 trạng thái sai lệch; trạng thái cuối trùng bit ở mọi chính sách; `batch_full_2` và `batch_full_5` trùng bit với `shard_full`. Số trạng thái được kiểm tra mỗi chuỗi: 20 (xử lý ngay), 8 (`batch_full_2`), 4 (`batch_full_5`), như v3.
  - Chi phí `shard_full` 24,8 %, `batch_full_2` 24,5 %, `batch_full_5` 12,0 % (tỉ số không phụ thuộc R_base) và độ trễ 1,00 / 1,85 và 2,15 / 4,95 trùng v3.
  - Một seed mất 0,8 phút với cấu hình `smoke`.
- **Sau smoke:** chỉ sửa nhãn trong `make_tables.py` (số seed và số chuỗi lấy từ config thay vì ghi cứng). Không định nghĩa nào thay đổi.
