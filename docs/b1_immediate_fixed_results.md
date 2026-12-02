# B1 Immediate-Fixed: kết quả

Ngày 2026-12-02.

**Kết luận chính**
- **B1-J: `immediate_fixed` cao hơn cả hai arm dùng twin.** Đây là chính sách luôn chạy `shard_fixed`, không dùng twin để quyết định.
  - So với `edf`: +0,98 yêu cầu/block. So với `dt_queue`: +0,70. Cả hai có p Holm < 0,0001.
  - J của `immediate_fixed` là 0,968, cao nhất trong 4 arm. `dt_queue` đạt 0,909, `edf` đạt 0,887.
- **B1-Q: chất lượng gần như không khác.**
  - `edf` cao hơn theo Wilcoxon (p Holm 0,037), nhưng chênh trung bình chỉ +0,0002 macro-F1, và khoảng tin cậy của trung bình chứa 0.
  - Với `dt_queue` thì không phát hiện được chênh lệch.
- **Hệ quả:** toàn bộ chênh `edf` − `immediate` đến từ việc được chạy 10 vòng. Để twin chọn lúc nào chạy Full không tăng J mà còn làm J giảm, và cũng không mua được chất lượng có độ lớn đáng kể.
- **Tính chính xác:** 324/324 chuỗi unlearn chính xác từng bit.

Protocol: [b1_immediate_fixed_plan.md](b1_immediate_fixed_plan.md), chốt ngày 2026-12-01. Lock có `frozen_utc` 2026-12-01T17:03:49Z. Tài liệu protocol nằm trong lock nên không được sửa; kết quả được ghi ở file này.

## Lần chạy
- **Phạm vi:** `results/b1_immediate_fixed/`, đủ 81/81 block và 324 chuỗi.
  - `complete.json` ghi `source_hashes_unchanged: true`.
  - `tests.json` ghi `sources_changed_since_lock: []` và `all_exact: true`.
- **Thời gian:** từ 2026-12-02 00:03 đến 06:52 (6 giờ 48 phút), không gián đoạn, không dùng `--resume`.
  - Khoảng cách lớn nhất giữa hai block liên tiếp xong là 9,1 phút, ứng với block dài nhất (tải 1,0 F).
  - Chế độ chống ngủ bật suốt lần chạy. Log không có lỗi.
- **Lệnh phân tích:** `python scripts/b1/analyze_b1.py results/b1_immediate_fixed`. Lệnh này sinh `report.md`, `tests.json`, `paired.csv`, `outcomes.csv` và `summary.csv`. Bộ phân tích audit lại toàn bộ log sự kiện bằng `audit_arm` của C1/C2 trước khi tính.
- **Dữ liệu:** utility đo trên calibration, ngưỡng Youden chọn trên validation. Tập test không được nạp.
- **Smoke:** `runs/b1_smoke` chỉ dùng để kiểm tra đường ống, không đưa vào phân tích.
- **Lưu ý về lock:** lock của B1 hash cả `scripts/dt/analyze_a7.py`, vì file này đã có trong `scripts/dt/` lúc chốt. Nếu sửa file đó, bộ phân tích B1 sẽ từ chối chạy lại.

## Kết quả theo arm
Mỗi arm có 972 yêu cầu (81 block × 12). "Thành công" (J) nghĩa là xong trước deadline **và** batch nằm trong ngân sách vòng gộp. Ba cột kết cục thất bại loại trừ nhau.

| Arm | Thành công | Tỉ lệ | Chỉ trễ | Chỉ vượt ngân sách | Cả hai | Thời gian phục vụ (s) | Latency p95 TB (s) | Chạy Full | F1 cal. | FPR cal. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `immediate_fixed` | 941 | 0,968 | 21 | 10 | 0 | 2776,6 | 8,57 | 0 | 0,9510 | 0,0768 |
| `dt_queue` | 884 | 0,909 | 63 | 21 | 4 | 3150,7 | 11,35 | 330 | 0,9509 | 0,0756 |
| `edf` | 862 | 0,887 | 78 | 23 | 9 | 3174,6 | 10,93 | 325 | 0,9512 | 0,0756 |
| `immediate` | 337 | 0,347 | 354 | 169 | 112 | 4472,9 | 19,23 | 972 | 0,9545 | 0,0715 |

Ở C1/C2, `dt_queue` và `edf` chạy Full cho khoảng 45 % yêu cầu; ở đây chỉ khoảng 34 %. Lý do là B1 có thêm họ `concentrated`, nơi Full trên shard lớn nhất hầu như không bao giờ vừa ngân sách.

## B1-J: số yêu cầu thành công mỗi block
Δ = X − `immediate_fixed`. Phép kiểm là Wilcoxon hai phía theo block, hiệu chỉnh Holm trên 2 phép so, α = 0,05. Cột thứ năm là số block X thắng / hòa / thua.

| X | Δ TB | CI 95 % | SD | Thắng/Hòa/Thua | p | p Holm | Kết luận |
|---|---:|---|---:|---|---:|---:|---|
| `edf` | −0,98 | [−1,40; −0,60] | 1,83 | 2/49/30 | < 0,0001 | < 0,0001 | `immediate_fixed` cao hơn |
| `dt_queue` | −0,70 | [−1,02; −0,42] | 1,39 | 3/48/30 | < 0,0001 | < 0,0001 | `immediate_fixed` cao hơn |

- **Độ lớn hiệu ứng:** cả hai chênh đều lớn hơn chênh nhỏ nhất phát hiện được mà protocol ước tính (0,46).
- **Các block X thắng:** chỉ 5 block, mỗi block thắng đúng +1 yêu cầu. 4 trong 5 block này thuộc `jitter_bandwidth`.
- **Các block X thua:** `edf` thua tới −9 yêu cầu ở một block. Phân bố chênh của `edf`:
  - 9 block −1, 9 block −2, 7 block −3;
  - 5 block từ −4 đến −9.

## B1-Q: macro-F1 calibration của mô hình cuối chuỗi
Δ = X − `immediate_fixed`. Phép kiểm như B1-J.

| X | Δ TB | CI 95 % | SD | Thắng/Hòa/Thua | p | p Holm | Kết luận |
|---|---:|---|---:|---|---:|---:|---|
| `edf` | +0,00015 | [−0,00048; +0,00072] | 0,0028 | 31/36/14 | 0,0185 | 0,0371 | `edf` cao hơn |
| `dt_queue` | −0,00011 | [−0,00081; +0,00054] | 0,0032 | 29/33/19 | 0,1821 | 0,1821 | không phát hiện được |

- **Vì sao Wilcoxon và khoảng tin cậy cho hai kết luận khác nhau với `edf`:**
  - Wilcoxon kiểm hướng của các chênh khác 0: có 31 block `edf` cao hơn và 14 block thấp hơn.
  - Trung bình của chênh thì gần 0, và khoảng tin cậy chứa 0.
  - Kết luận theo protocol là "`edf` cao hơn", nhưng độ lớn không đáng kể.
- **So với khoảng cách giữa luôn Full và luôn Fixed:** khoảng cách này là 0,0035. `edf` lấy lại được khoảng 4 % của nó; `dt_queue` thì −3 %.
- **Các block hòa:** 36 block hòa của `edf` (33 block của `dt_queue`) là các block mà arm đó kết thúc với số vòng của từng shard giống hệt `immediate_fixed`. Khi đó mô hình cuối giống nhau, nên F1 trùng tuyệt đối (xem phần hậu kiểm).

## Đối chiếu với dự đoán ghi trước khi chạy
1. **J: đúng về hướng và tần suất, sai ở ngoại lệ dự kiến.**
   - Đúng: `immediate_fixed` ≥ `edf` ở 79/81 block.
   - Sai: protocol dự kiến `immediate_fixed` chỉ có thể thua khi có stress. Thực tế, `jitter_bandwidth` lại là môi trường `immediate_fixed` hơn nhiều nhất: −2,00 so với `edf` và −1,59 so với `dt_queue` mỗi block.
   - `immediate_fixed` chỉ có 10 yêu cầu "chỉ vượt ngân sách", tất cả ở `jitter_bandwidth`. Lượt Fixed của các arm dùng twin cũng vượt ngân sách với số yêu cầu tương tự ở đó (9–10; xem phần hậu kiểm), nên lợi thế dự kiến nhờ ngân sách gộp lớn hơn không xuất hiện.
2. **F1: sai với `dt_queue`, đúng về hướng nhưng không đáng kể về độ lớn với `edf`.**
   - Protocol dự đoán `immediate_fixed` < `edf` và `dt_queue`.
   - Thực tế: chênh với `dt_queue` là −0,0001 (không phát hiện được); chênh với `edf` là +0,0002.
   - Ghi chú trong protocol rằng các arm full/fixed thấp hơn arm luôn Full khoảng 0,005 vẫn đúng: ở đây là −0,0033 đến −0,0035.
3. **Cách đọc theo protocol:**
   - **`edf`:** B1-J cho `immediate_fixed` cao hơn và B1-Q cho `edf` cao hơn, nên rơi đúng vào trường hợp 1 theo câu chữ. Viết thành cặp (J, F1):
     - `edf` (0,887; 0,9512);
     - `immediate_fixed` (0,968; 0,9510).

     Trường hợp 1 được viết với giả định "cùng mức J". Ở đây J của `edf` thấp hơn, nên cặp số cho thấy `edf` trả 8 điểm phần trăm J để đổi lấy 0,0002 F1.
   - **`dt_queue`:** B1-J cho `immediate_fixed` cao hơn và B1-Q không phát hiện được. Protocol không viết trước cách đọc cho trường hợp này: trường hợp 3 đòi hỏi B1-J cũng không phát hiện được.
     - Ở đây chỉ ghi cách đọc trực tiếp, không chọn quy tắc sau khi đã thấy kết quả: trong cấu hình này, so với luôn chạy Fixed, `dt_queue` không có lợi thế đo được trên cả hai mặt, và J thấp hơn.
   - **Trường hợp 2 (twin đóng góp vào J):** không xảy ra với arm nào.

## Mô tả (khai báo trước, không kiểm định)

**FPR calibration**, Δ = X − `immediate_fixed`:

| X | Δ TB | CI 95 % | Cao hơn/Hòa/Thấp hơn |
|---|---:|---|---|
| `edf` | −0,0011 | [−0,0020; −0,0003] | 13/36/32 |
| `dt_queue` | −0,0012 | [−0,0022; −0,0002] | 19/33/29 |

FPR của `immediate_fixed` cao hơn khoảng 0,1 điểm phần trăm. Mức này bằng khoảng 1/5 khoảng cách giữa luôn Full và luôn Fixed (0,0715 so với 0,0768).

**Chênh J theo họ, mức tải và môi trường** (yêu cầu/block):

| Cặp \ họ | `concentrated` | `proportional` | `spread` |
|---|---:|---:|---:|
| `edf` − `immediate_fixed` | −0,52 | −1,22 | −1,19 |
| `dt_queue` − `immediate_fixed` | −0,56 | −0,63 | −0,93 |
| `dt_queue` − `edf` | −0,04 | +0,59 | +0,26 |
| `edf` − `immediate` | +8,00 | +6,78 | +4,67 |
| `immediate_fixed` − `immediate` | +8,52 | +8,00 | +5,85 |

| Cặp \ tải | 0,2 F | 0,5 F | 1,0 F |
|---|---:|---:|---:|
| `edf` − `immediate_fixed` | −2,00 | −0,48 | −0,44 |
| `dt_queue` − `immediate_fixed` | −1,30 | −0,56 | −0,26 |
| `dt_queue` − `edf` | +0,70 | −0,07 | +0,19 |
| `edf` − `immediate` | +5,52 | +6,70 | +7,22 |
| `immediate_fixed` − `immediate` | +7,52 | +7,19 | +7,67 |

| Cặp \ môi trường | `none` | `gradual_clients` | `jitter_bandwidth` |
|---|---:|---:|---:|
| `edf` − `immediate_fixed` | −0,15 | −0,78 | −2,00 |
| `dt_queue` − `immediate_fixed` | −0,04 | −0,48 | −1,59 |
| `dt_queue` − `edf` | +0,11 | +0,30 | +0,41 |
| `edf` − `immediate` | +5,96 | +6,41 | +7,07 |
| `immediate_fixed` − `immediate` | +6,11 | +7,19 | +9,07 |

- `immediate_fixed` không thua ở ô gộp nào.
- Thiệt hại của các arm dùng twin lớn nhất ở tải quá mức (0,2 F) và khi có stress băng thông. Không có stress thì gần như hòa (`none`: −0,15 và −0,04).

**Yêu cầu có batch vượt ngân sách gộp, theo môi trường:**

| Arm | `none` | `gradual_clients` | `jitter_bandwidth` |
|---|---:|---:|---:|
| `immediate_fixed` | 0 | 0 | 10 |
| `dt_queue` | 0 | 4 | 21 |
| `edf` | 0 | 5 | 27 |
| `immediate` | 91 | 87 | 103 |

**Các cặp để đặt cạnh C1/C2.** Đây là lần chạy mới trên seed mới, không phải kiểm định lại C1.

| Cặp | B1: Δ J | CI 95 % | Thắng/Hòa/Thua | B1: Δ F1 | C1/C2: Δ J |
|---|---:|---|---|---|---|
| `dt_queue` − `edf` | +0,27 | [−0,01; +0,57] | 19/54/8 | −0,0003 [−0,0007; +0,0001] | +0,20 [−0,15; +0,56] |
| `edf` − `immediate` | +6,48 | [+5,91; +7,05] | 81/0/0 | −0,0033 [−0,0039; −0,0028] | +4,94 (chỉ `spread`, `proportional`) |
| `immediate_fixed` − `immediate` | +7,46 | [+6,96; +7,96] | 81/0/0 | −0,0035 [−0,0039; −0,0031] | chưa đo |

- `dt_queue` − `edf` lặp lại kết quả C1/C2: lợi thế nhỏ, khoảng tin cậy chạm 0.
- `edf` − `immediate` lớn hơn C1/C2 vì B1 có họ `concentrated` (+8,00). Riêng hai họ C1/C2 dùng, B1 cho +4,67 (`spread`) và +6,78 (`proportional`).

## Hậu kiểm (làm sau khi xem kết quả, không kiểm định, không được tuyên bố)
Script: [scripts/b1_posthoc/failure_breakdown.py](../scripts/b1_posthoc/failure_breakdown.py). Script này chỉ đọc log sự kiện và `final.json` của lần chạy chính.

Script để ngoài `scripts/b1/` vì lock của B1 hash mọi file `.py` trong thư mục đó; thêm file vào đó sẽ khiến bộ phân tích từ chối chạy lại.

### 1. Các yêu cầu thất bại thêm đến từ đâu
- **Chuỗi bận** là một dãy lượt chạy liên tiếp, không có lúc worker rảnh.
- Một yêu cầu **thất bại** nếu trễ hạn, hoặc nếu batch của nó vượt ngân sách gộp.

| Arm | Thất bại | Trong lượt Full | Fixed trễ, có Full trước đó trong cùng chuỗi bận | Fixed trễ, không có Full trước đó | Fixed chỉ vượt ngân sách |
|---|---:|---:|---:|---:|---:|
| `immediate_fixed` | 31 | 0 | 0 | 21 | 10 |
| `dt_queue` | 88 | 22 | 55 | 2 | 9 |
| `edf` | 110 | 25 | 75 | 0 | 10 |

- **Nguồn thất bại lớn nhất là chờ sau Full, không phải Full tự hỏng.**
  - Mọi yêu cầu Fixed bị trễ của `edf` (75/75) đều nằm sau một lượt Full trong cùng chuỗi bận. Với `dt_queue` là 55/57.
  - Bản thân lượt Full phần lớn thành công:
    - `edf`: 250/271 lượt Full thành công trọn vẹn (92 %);
    - `dt_queue`: 256/275 (93 %).
- **Giải thích có thể (giả thuyết, chưa tách bằng thí nghiệm):**
  - Quy tắc của `edf` chỉ kiểm batch đang xét ([orchestration.py:218](../src/dt/orchestration.py#L218)), tức là ngân sách của batch và deadline của yêu cầu cũ nhất trong batch.
  - Thời gian Full chạy thêm (khoảng gấp đôi Fixed) đẩy các yêu cầu đến sau qua deadline.
  - `dt_queue` cho thấy cùng mẫu hình này.
- **Dự báo sai dưới stress là nguồn thứ hai.**
  - 17 lượt Full của `edf` và 14 lượt Full của `dt_queue` vượt ngân sách. Không lượt nào bị ép chạy (`forced_over_budget` đều sai), và ở cả 31 lượt, cận trên dự báo đều nằm trong ngân sách.
  - Thất bại trong lượt Full tập trung ở `jitter_bandwidth`: 18/25 với `edf`, 17/22 với `dt_queue`.
  - Ở `none` không có lượt Full nào thất bại. 4 thất bại của `edf` ở đó đều là yêu cầu Fixed trễ vì chờ sau Full.
- **Không nên cộng các số đếm này thành phản thực:**
  - `immediate_fixed` cũng có 21 yêu cầu trễ do tắc nghẽn mà không có Full nào, nên không phải cả 75 yêu cầu kia đều sẽ kịp nếu không chạy Full.
  - Phép so có cặp đúng là B1-J ở trên.

### 2. Vì sao chạy Full cho khoảng 1/3 yêu cầu mà F1 gần như không đổi
- **F1 chỉ phụ thuộc số vòng cuối của mỗi shard.** Mọi arm xóa cùng một tập dòng, và train là tất định. Vì vậy F1 calibration cuối chuỗi là một hàm chỉ của số vòng cuối cùng của mỗi shard.
  - Kiểm tra trên dữ liệu: block nào có cùng `shard_rounds` thì có F1 trùng tuyệt đối, không có ngoại lệ.
  - Số block mà `edf` kết thúc giống hệt `immediate_fixed` là 36/81; với `dt_queue` là 33/81. Đây đúng là số block hòa trong B1-Q.
- **Hệ quả:** B1-Q (và thước đo F1 của C1/C2) chỉ thấy chính sách của yêu cầu cuối cùng trên mỗi shard. Các lượt Full trước đó không để lại dấu vết nào trong thước đo.
- **Tỉ lệ shard có yêu cầu kết thúc ở 20 vòng:**
  - `edf`: 86/225 (38 %); `dt_queue`: 93/225 (41 %).
  - Ở `concentrated` gần như không có: 0,11 và 0,07 shard mỗi block.
- **F1 không tăng đều theo số shard ở 20 vòng.** Tính theo phần khoảng cách luôn Fixed → luôn Full lấy lại được:

  | Số shard có yêu cầu kết thúc ở 20 vòng | `edf` | `dt_queue` |
  |---|---:|---:|
  | 1 | −0,81 (n = 15) | −0,89 (n = 14) |
  | 2 | −0,07 (n = 19) | −0,24 (n = 23) |
  | 3 | +0,25 (n = 11) | +0,25 (n = 11) |

  - Trộn shard 10 vòng với shard 20 vòng không cho kết quả cộng tuyến tính: chỉ một shard ở 20 vòng còn làm F1 thấp hơn để tất cả ở 10 vòng.
  - Đây là quan sát trên các ô nhỏ, không kiểm định.

## Kết luận được và không được tuyên bố

**Được tuyên bố.** Phạm vi: một máy, một worker, S = 4, 12 yêu cầu sample-level, B = 0,75 F, D = 1,5 F, 3 họ, 3 seed mới, chỉ đo trên calibration.
1. Luôn chạy `shard_fixed` mà không dùng twin đạt nhiều yêu cầu thành công đồng thời hơn `edf` (+0,98 yêu cầu/block) và `dt_queue` (+0,70 yêu cầu/block), với p Holm < 0,0001.
2. Chênh lệch giữa các arm dùng twin và chiến lược luôn Full đến từ việc được chạy 10 vòng:
   - `immediate_fixed` − `immediate` = +7,46, lớn hơn `edf` − `immediate` = +6,48;
   - giá phải trả về macro-F1 calibration là như nhau (−0,0035 và −0,0033).
3. Về chất lượng, việc dùng twin để chọn lúc chạy Full không tạo ra chênh lệch có độ lớn đáng kể:
   - `edf` +0,0002 macro-F1 (Wilcoxon p Holm 0,037; khoảng tin cậy của trung bình chứa 0);
   - `dt_queue` không phát hiện được.
4. 324/324 chuỗi unlearn chính xác từng bit.

**Không được tuyên bố:**
- Twin, `edf` hay `dt_queue` làm tăng J so với một chính sách không dùng twin.
- Twin cải thiện chất lượng mô hình ở mức có ý nghĩa thực tế.
- Kết quả ở B, D, K hoặc S khác. Đặc biệt, với B lớn hơn, Full vừa ngân sách thường xuyên hơn và kết quả có thể khác; điều này chưa được đo.
- Cơ chế ở phần hậu kiểm (Full làm trễ các yêu cầu đến sau, cách F1 phụ thuộc số shard ở 20 vòng). Đây là giả thuyết rút ra sau khi xem kết quả.
- Các cặp mô tả không phải là kiểm định lại C1 hay C2.
- Mọi mục trong bảng "Không được tuyên bố" của [dt_orchestration_plan.md](dt_orchestration_plan.md).

## Hệ quả cho các kết luận trước
- **Kết luận 2 của C1/C2** ("`dt_queue` vượt hẳn ba chiến lược luôn chạy full"):
  - Vẫn đúng như một phép so sánh.
  - Nhưng không còn là bằng chứng cho vai trò của twin, vì một chính sách không có twin vượt cả `dt_queue`.
  - Ở mọi chỗ luận văn so `dt_queue` với các chiến lược luôn Full, cần đặt thêm dòng `immediate_fixed`. Nếu không, người đọc sẽ quy khoảng cách đó cho twin.
- **"Cách đọc hợp lý nhất" của C1/C2:** đã quy lợi ích cho thành phần chung "dùng twin để dự báo, rồi hạ xuống `shard_fixed` khi Full không vừa". B1 tách thành phần đó ra:
  - phần có ích là hạ xuống `shard_fixed`;
  - phần dùng dự báo để cho phép chạy Full làm giảm J trong cấu hình này.
- **Mở rộng `concentrated`:** đã ghi rằng lợi thế ở họ này đến từ việc hạ xuống `shard_fixed`. B1 nhất quán với điều đó và mở rộng nó ra cả ba họ.
- **Phân tích độ nhạy:** lợi thế của `dt_queue` so với `edf` khi deadline chặt, stress nặng hoặc K = 24 là so sánh giữa hai arm cùng dùng twin. Ở các cấu hình đó chưa có arm luôn Fixed, nên chưa biết lợi thế có còn khi so với `immediate_fixed` hay không.
