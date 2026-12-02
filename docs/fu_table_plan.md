# Bảng FU: unlearn chính xác theo shard so với retrain và original

**Trạng thái: CHỐT ngày 2026-11-22, trước lần chạy chính.** Runner ghi hash (sau khi đổi CRLF thành LF) của tài liệu này, config và mã nguồn vào `results/fu_table/protocol_lock.json` trước lần fit đầu tiên.
- **Tập đánh giá:** cả calibration và test, theo quyết định của người dùng ngày 2026-11-22 (xem mục "Tập đánh giá").
- **Bối cảnh:** viết ngày 2026-11-21, trong lúc đợt quét độ nhạy ([dt_sensitivity_plan.md](dt_sensitivity_plan.md)) đang chạy. Runner từ chối chạy khi đợt quét chưa xong, vì cả hai cùng đo thời gian thực trên máy này. Đợt quét đã xong lúc 18:35 ngày 2026-11-22.

## Mục đích
Đây là bảng tổng kết phần FU theo đề cương. Bảng so sánh model sau unlearn với **retrain từ đầu** (chuẩn vàng) và với **original** trên ba nhóm chỉ số:
- độ khớp với retrain;
- utility: macro-F1, FPR, recall attack, ROC-AUC;
- chi phí: thời gian xử lý, độ trễ p95.

Bảng dùng pipeline hiện tại, như C1/C2: dữ liệu có `log1p`, cấu hình `standard`, ngưỡng Youden chọn lại trên validation sau mỗi thao tác. Kết quả shard v3 ([shard_v3_results.md](shard_v3_results.md)) có phần lớn các cột này nhưng không dùng được cho bảng tổng kết vì:
- dùng dữ liệu chưa có `log1p` (FPR khoảng 0,32);
- dùng ngưỡng mặc định;
- không có ROC-AUC;
- không retrain sau mỗi yêu cầu.

Bảng này **không** thêm luận điểm mới. `shard_full` trùng từng bit với retrain là hệ quả của cách xây dựng (mệnh đề trong khóa luận, đã kiểm tra ở v3 G1 và ở các bước audit của C1/C2). Bảng định lượng ba điều:
- tính chính xác đó tiết kiệm bao nhiêu chi phí so với retrain;
- `shard_fixed` cách retrain bao xa;
- original cách retrain bao xa, tức ảnh hưởng của dữ liệu cần xóa.

## Mô hình (các hàng của bảng)
| Hàng | Định nghĩa |
|---|---|
| `original` | Ensemble 4 shard, mỗi shard train R_base = 20 vòng trên toàn bộ D |
| `retrain` | Ensemble cùng cấu trúc; mọi shard train lại từ khởi tạo mới (seed của shard) trong 20 vòng trên D \ F. Đây là chuẩn mà unlearn chính xác phải bằng |
| `shard_full` | Unlearn: chỉ shard chứa yêu cầu được train lại từ đầu, 20 vòng |
| `shard_fixed` | Unlearn: shard đó train lại từ đầu 10 vòng (R_base / 2, như Rapid Retraining của DynamicFU) |
| `original_single`, `retrain_single` | Model đơn: một shard chứa cả 20 client, tức FedAvg thông thường, train trên D và train lại trên D \ F. Đây là tham chiếu không chia shard, để thấy cái giá về utility và chi phí của việc chia shard |

## Đơn vị và quy trình
- **Dữ liệu và cấu hình:** như C1/C2.
  - Dữ liệu `connected_v3_auxfit_log1p_seed42`; partition seed 42, Dirichlet 0,5, 20 client.
  - S = 4 shard; cấu hình `standard`; 2 luồng; thuật toán deterministic.
- **Đơn vị** = (seed, họ chuỗi).
  - 10 seed mới 76042–76051, không trùng seed của protocol hay thiết kế nào trước đó. Số seed lấy như v2/v3.
  - 2 họ chuỗi `spread` và `proportional`.
  - Tổng cộng 20 đơn vị.
- **Chuỗi:** 12 yêu cầu sample-level mỗi đơn vị (`stream_requests`, seed luồng 86000 + 100·repeat), như C1/C2.
- **Xử lý:**
  - Mỗi yêu cầu được xử lý ngay và riêng: một thao tác cho mỗi yêu cầu, không gom lô, không hàng đợi, lần lượt bằng `shard_full`, `shard_fixed` và `retrain`.
  - Thứ tự ba mô hình xoay vòng theo yêu cầu và đơn vị, để mỗi mô hình đứng ở mỗi vị trí số lần như nhau.
- **Phần được tính giờ** của một thao tác gồm thao tác đó cộng việc chọn lại ngưỡng trên validation. Đây là ranh giới "model sẵn sàng", như C1/C2.
- **Sau yêu cầu cuối:**
  - chạy `verify_bit_exact` cho hai model unlearn (ngoài phần tính giờ);
  - fit model đơn, rồi retrain nó từ đầu trên D \ F một lần.
- **Chất lượng** đo ngoài phần tính giờ, trên **cả hai** tập đánh giá, với ngưỡng riêng của từng model (chọn trên validation). Các cột về trọng số và về F không phụ thuộc tập đánh giá.

## Định nghĩa các cột
| Cột | Định nghĩa |
|---|---|
| Trùng bit với retrain | Ở trạng thái cuối, mọi shard có trọng số giống hệt (`torch.equal`) model retrain cùng kiến trúc. Báo cáo tỉ lệ đơn vị |
| Trùng bit với retrain cùng số vòng | `verify_bit_exact`: so với retrain từ đầu có cùng số vòng của từng shard. Cột này cho thấy `shard_fixed` cũng unlearn chính xác, nhưng so với một retrain 10 vòng |
| Trùng dự đoán với retrain | Tỉ lệ dòng có nhãn dự đoán trùng retrain (mỗi model dùng ngưỡng của nó), trên tập đánh giá và trên F (các dòng train đã xóa) |
| MAE P(attack) trên F | Trung bình \|σ(margin model) − σ(margin retrain)\| trên F, tức ảnh hưởng còn sót của dữ liệu đã xóa (RQ-FU1 của đề cương) |
| Macro-F1, FPR, recall attack | Trên tập đánh giá, tại ngưỡng của model. CSV có thêm giá trị tại ngưỡng 0 |
| ROC-AUC | Tính trên margin, không phụ thuộc ngưỡng |
| Thời gian xử lý / yêu cầu | Thời gian thao tác cộng chọn ngưỡng; trung bình theo đơn vị |
| p95 thời gian xử lý | Phân vị 95 của mọi yêu cầu gộp lại |
| p95 độ trễ FIFO, tải ρ | Một worker, đến trước phục vụ trước, một yêu cầu mỗi thao tác. Thời điểm đến của chuỗi được nhân với ρ·F (F = thời gian full của shard lớn nhất, đo lúc fit, như C1/C2); thời gian phục vụ là thời gian đo được; ρ ∈ {0,2; 1,0}. Tính sau khi chạy, không chạy vòng thời gian thực |
| Dòng × vòng / yêu cầu | Chi phí không phụ thuộc phần cứng |
| Retrain / unlearn | Tỉ số thời gian, và tỉ số dòng × vòng, tính theo đơn vị |

## Thống kê
- **Trung bình** theo đơn vị, với khoảng tin cậy bootstrap percentile 95 % (10.000 lần lấy mẫu lại đơn vị, seed 1).
- **Chênh lệch** ghép cặp theo đơn vị, so với retrain cùng kiến trúc.
- **Phân vị p95:** gộp mọi yêu cầu; khoảng tin cậy bằng cách lấy mẫu lại đơn vị, mỗi đơn vị giữ nguyên các yêu cầu của nó.
- **Không kiểm định giả thuyết.** Các kỳ vọng nêu trước khi chạy:
  - `shard_full` trùng bit với retrain ở 100 % đơn vị. Nếu không, đó là lỗi: được báo cáo nguyên trạng và không giải thích lại.
  - `shard_fixed` không trùng bit với retrain 20 vòng, nhưng trùng bit với retrain cùng số vòng. Chênh utility so với retrain được đặt cạnh biên −0,02 macro-F1 đã dùng ở C1/C2, chỉ để tham khảo, không phải cổng đạt/trượt.
  - Retrain / unlearn về dòng × vòng xấp xỉ (tổng số dòng) / (số dòng của shard bị chạm). Con số này khoảng S nếu các shard bằng nhau, và gấp đôi với `shard_fixed`. Thời gian thực có thể khác do overhead.
- `make_fu_table.py` sinh `table.md` và các file CSV.

## Điều kiện chạy
- **Chỉ chạy khi máy rảnh.**
  - Runner từ chối chạy khi đợt quét độ nhạy còn chạy.
  - Cờ `--allow-concurrent` chỉ dùng để gỡ lỗi. Lock ghi lại việc dùng cờ này, và thời gian đo được khi đó không được báo cáo.
- **Môi trường máy:** cắm sạc; runner tự chống ngủ và tự đặt chế độ hiệu năng.
- **Smoke trước:** chạy `tests/test_fu_table_run.py` và `configs/fu_table_smoke.json` (seed 7, 3 yêu cầu, không phải bằng chứng). Sau smoke chỉ được sửa lỗi không làm đổi các định nghĩa ở trên; mọi thay đổi ghi vào mục "Lịch sử bản nháp".
- **Ước tính thời gian:** khoảng 5–6 phút mỗi đơn vị, tức khoảng 2 giờ cho 20 đơn vị.

## Không phải luận điểm
- Không đo quyền riêng tư (MIA): trên dữ liệu này MIA không có sức mạnh, kể cả với model original ([fu_freeze.md](fu_freeze.md)).
- Độ trễ FIFO ở đây không gom lô và không có DT. Độ trễ khi có DT và gom lô là kết quả của C1/C2.
- Thời gian là của máy này (laptop, 2 luồng). Dòng × vòng là thước đo không phụ thuộc phần cứng.
- Model đơn chỉ là tham chiếu, không phải một phương pháp unlearn.

## Tập đánh giá
Quyết định ngày 2026-11-22: đánh giá trên **cả hai** tập (`eval_splits` = `calibration`, `test`), trong cùng một lần chạy, không train thêm.
- **Calibration:** so trực tiếp được với v3 và C1/C2.
- **Test:** đánh giá cuối. Đây là lần đầu tập test được nạp trong đề tài.
  - Runner kiểm hash `test.npz` theo manifest và kiểm tra test không trùng ID hay nhóm với các tập train, validation, calibration.
  - **Sau lần chạy này, không được chỉnh bất cứ thứ gì** (mô hình, ngưỡng, cấu hình, protocol của bất kỳ thí nghiệm nào) theo kết quả trên test.

## Lịch sử bản nháp
- **2026-11-21:** bản đầu, với `eval_split` = `calibration` và một quyết định còn mở.
- **2026-11-22, trước smoke:** test tích hợp `tests/test_fu_table_run.py` đạt.
- **2026-11-22, smoke 1** (`results/fu_table_smoke_v1_calibration`, chỉ calibration): đạt.
  - `shard_full` trùng từng bit với retrain; `shard_fixed` trùng bit với retrain cùng số vòng.
  - Thời gian xử lý mỗi yêu cầu: retrain khoảng 16,8 s, `shard_full` khoảng 4,2 s, `shard_fixed` khoảng 2,1 s.
  - Đơn vị 3 yêu cầu mất 2,6 phút, nên ước tính lần chạy chính khoảng 2 giờ.
- **Thay đổi sau smoke 1,** theo quyết định của người dùng về tập đánh giá:
  - đánh giá trên cả hai tập: `models.csv` có một hàng cho mỗi (model, tập), `curve.csv` có thêm cột `split`;
  - bảng tách thành "Độ khớp với retrain" (không phụ thuộc tập) và "Utility trên <tập>";
  - hàng retrain hiển thị "chuẩn" ở các cột so với chính nó.

  Không định nghĩa nào khác thay đổi. Sau đó chạy lại test tích hợp (đạt) và smoke 2.
- **2026-11-22, smoke 2** (`results/fu_table_smoke`, cả hai tập): đạt.
  - Số liệu trên calibration trùng smoke 1 đến từng chữ số, tức tất định.
  - Tập test được nạp lần đầu ở smoke 2 (seed 7, 3 yêu cầu, không phải bằng chứng).
