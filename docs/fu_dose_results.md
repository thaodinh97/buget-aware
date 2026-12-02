# Đường cong liều – đáp ứng: xóa bao nhiêu thì hành vi model thay đổi

**Loại thí nghiệm:** khám phá, chạy theo yêu cầu của người dùng ngày 2026-11-22, **không có protocol chốt trước**. Các điều kiện được cố định trong docstring của `scripts/fu_dose/run_fu_dose.py` trước khi chạy và không đổi sau khi xem kết quả. Thí nghiệm được làm vì bảng FU ([fu_table_results.md](fu_table_results.md)) cho thấy model original gần như trùng retrain.

**Lần chạy:** bắt đầu 21:10 ngày 2026-11-22; 5 seed (77042–77046) chạy song song, mỗi seed khoảng 5 phút. Không đo thời gian, nên chạy song song không ảnh hưởng kết quả.

**Số liệu:**
- [results/fu_dose/summary.md](../results/fu_dose/summary.md) có toàn bộ bảng.
- `conditions_all.csv` và `types_all.csv` chứa số liệu thô.
- `run.json` ghi hash dữ liệu, hash script và commit.

## Bảng tổng kết theo từng kiểu xóa
Các bảng đo trên calibration, trung bình 5 seed. Mỗi hàng là một model; các ô là giá trị tuyệt đối.
- **Original:** model train trên toàn bộ dữ liệu, chưa xóa gì.
- **Mức nhiễu:** model train trên cùng toàn bộ dữ liệu nhưng khác seed. Khoảng cách giữa hàng này và Original là mức dao động tự nhiên. Một hàng "sau khi xóa" chỉ cho thấy hành vi thay đổi khi nó khác Original **nhiều hơn** mức này.
- **Sau khi xóa:** model train lại từ đầu trên phần dữ liệu còn lại. Unlearn chính xác cho ra đúng model này.

### 1. Xóa ngẫu nhiên một phần dữ liệu
| Mô hình | Trùng dự đoán với Original | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí unlearn chính xác |
|---|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | chuẩn | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| *Mức nhiễu (khác seed)* | *99,78 %* | *0,9549* | *0,0695* | *0,9795* | *0,9824* | – |
| Sau khi xóa 1 % | 99,63 % | 0,9565 | 0,0723 | 0,9819 | 0,9824 | bằng retrain toàn bộ |
| Sau khi xóa 5 % | 99,77 % | 0,9546 | 0,0700 | 0,9794 | 0,9822 | bằng retrain toàn bộ |
| Sau khi xóa 10 % | 99,68 % | 0,9549 | 0,0718 | 0,9802 | 0,9813 | bằng retrain toàn bộ |
| Sau khi xóa 25 % | 99,67 % | 0,9536 | 0,0715 | 0,9789 | 0,9790 | bằng retrain toàn bộ |
| **Sau khi xóa 50 %** | **99,06 %** | **0,9450** | 0,0754 | **0,9718** | **0,9758** | bằng retrain toàn bộ |

Từ 1 % đến 25 %, các con số gần như bằng Original, trong mức nhiễu. Phải xóa tới một nửa dữ liệu thì macro-F1 mới giảm khoảng 1 điểm. Dòng bị xóa nằm rải rác ở mọi client, nên cả 4 shard đều phải train lại.

### 2. Xóa trọn một số client
| Mô hình | Trùng dự đoán với Original | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí unlearn chính xác |
|---|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | chuẩn | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| *Mức nhiễu (khác seed)* | *99,78 %* | *0,9549* | *0,0695* | *0,9795* | *0,9824* | – |
| Sau khi xóa 1 client (7,4 % dữ liệu) | 99,63 % | 0,9533 | 0,0708 | 0,9784 | 0,9808 | **0,18 lần** retrain toàn bộ |
| Sau khi xóa 2 client (6,9 %) | 99,66 % | 0,9551 | 0,0752 | 0,9815 | 0,9804 | 0,35 lần |
| Sau khi xóa 5 client (34,2 %) | 99,49 % | 0,9519 | 0,0780 | 0,9794 | 0,9782 | 0,78 lần |

Hành vi model gần như không đổi, kể cả khi mất 5 client (một phần ba dữ liệu). Đây là kiểu xóa duy nhất mà chia shard giúp nhanh hơn: chỉ shard chứa các client đó phải train lại.

### 3. Xóa trọn một loại tấn công
**Recall của chính loại bị xóa.** Mỗi cột là một thí nghiệm riêng; số trong ngoặc là phần trăm tập train bị xóa.

| Mô hình | `dos` (14,2 %) | `mitm` (0,23 %) | `xss` (8,1 %) | `ddos` (5,1 %) | `backdoor`¹ (16,3 %) | `scanning` (14,5 %) | `password` (4,3 %) | `injection` (4,5 %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | 0,561 | 0,948 | 0,997 | 0,994 | 0,935 | 0,997 | 0,997 | 0,998 |
| *Mức nhiễu (khác seed)* | *0,561* | *0,955* | *0,997* | *0,994* | *0,929* | *0,997* | *0,997* | *0,998* |
| **Sau khi xóa chính loại đó** | **0,387** | **0,893** | **0,982** | 0,986 | 0,888 | 0,996 | 0,997 | 0,998 |

¹ `backdoor` đo trên validation (34 dòng), vì calibration chỉ có 36 dòng loại này. `ransomware` không có trong bảng: model không phát hiện được dòng `ransomware` nào trên validation (28 dòng), kể cả trước khi xóa.

**Chỉ số tổng** khi xóa trọn một loại tấn công:

| Mô hình | Trùng dự đoán với Original | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí unlearn chính xác |
|---|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | chuẩn | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| *Mức nhiễu (khác seed)* | *99,78 %* | *0,9549* | *0,0695* | *0,9795* | *0,9824* | – |
| Sau khi xóa `dos` | 99,18 % | 0,9494 | 0,0635 | 0,9722 | 0,9750 | bằng retrain toàn bộ |
| Sau khi xóa `mitm` | 99,70 % | 0,9537 | 0,0677 | 0,9777 | 0,9830 | bằng retrain toàn bộ |
| Sau khi xóa `xss` | 99,54 % | 0,9532 | 0,0699 | 0,9780 | 0,9818 | bằng retrain toàn bộ |
| Sau khi xóa `scanning` | 99,79 % | 0,9553 | 0,0671 | 0,9791 | 0,9833 | bằng retrain toàn bộ |

Kiểu xóa này làm hành vi đổi rõ nhất, nhưng chỉ ở **chính loại bị xóa**:
- Xóa `dos` làm model bỏ sót thêm 17 % số dòng `dos`.
- Xóa chỉ 268 dòng `mitm` làm model bỏ sót thêm 5 % số dòng `mitm`.
- Trong khi đó, các chỉ số tổng ở bảng thứ hai gần như không đổi.
- `scanning`, `password`, `injection` không bị ảnh hưởng: model vẫn nhận ra chúng nhờ đặc trưng chung với các loại tấn công khác.
- Các loại tấn công có mặt ở mọi client, nên cả 4 shard đều phải train lại.

## So với retrain: unlearn theo từng kiểu xóa
Phần chạy bổ sung (`scripts/fu_dose/run_fu_dose_unlearn.py`, `results/fu_dose/unlearn/`), cùng 5 seed và cùng các kiểu xóa.

**Các mô hình so sánh:**
- **Retrain:** train lại cả 4 shard từ đầu trên phần dữ liệu còn lại. Đây là chuẩn để so sánh.
- **`shard_full`:** chỉ train lại các shard có dòng bị xóa, 20 vòng.
- **`shard_fixed`:** các shard đó chỉ train lại 10 vòng.

**Đo lường:** chi phí là dòng × vòng so với retrain (không đo thời gian thực vì các seed chạy song song). Utility đo trên calibration.

**Kiểm tra:** `shard_full` trùng từng bit với retrain ở **85/85** trường hợp (17 kiểu xóa × 5 seed). Retrain cũng cho đúng các giá trị của lần chạy đầu, tức kết quả tái lập được.

**Xóa ngẫu nhiên 10 %**

| Mô hình | Trùng bit với retrain | Trùng dự đoán với retrain | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí so với retrain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | 0/5 | 99,68 % | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| Retrain từ đầu (chuẩn) | chuẩn | chuẩn | 0,9549 | 0,0718 | 0,9802 | 0,9813 | 1,00 |
| **Unlearn `shard_full`** | **5/5** | 100 % | 0,9549 | 0,0718 | 0,9802 | 0,9813 | 1,00 |
| Unlearn `shard_fixed` | 0/5 | 99,39 % | 0,9483 | 0,0756 | 0,9752 | 0,9793 | 0,50 |

**Xóa ngẫu nhiên 50 %**

| Mô hình | Trùng bit với retrain | Trùng dự đoán với retrain | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí so với retrain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | 0/5 | 99,06 % | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| Retrain từ đầu (chuẩn) | chuẩn | chuẩn | 0,9450 | 0,0754 | 0,9718 | 0,9758 | 1,00 |
| **Unlearn `shard_full`** | **5/5** | 100 % | 0,9450 | 0,0754 | 0,9718 | 0,9758 | 1,00 |
| Unlearn `shard_fixed` | 0/5 | 99,14 % | 0,9478 | 0,0859 | 0,9780 | 0,9728 | 0,50 |

**Xóa trọn 1 client (7,4 % dữ liệu)**

| Mô hình | Trùng bit với retrain | Trùng dự đoán với retrain | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí so với retrain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | 0/5 | 99,63 % | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| Retrain từ đầu (chuẩn) | chuẩn | chuẩn | 0,9533 | 0,0708 | 0,9784 | 0,9808 | 1,00 |
| **Unlearn `shard_full`** | **5/5** | 100 % | 0,9533 | 0,0708 | 0,9784 | 0,9808 | **0,18** |
| Unlearn `shard_fixed` | 0/5 | 99,67 % | 0,9537 | 0,0716 | 0,9790 | 0,9810 | **0,09** |

**Xóa trọn loại `mitm` (0,23 % dữ liệu)**

| Mô hình | Trùng bit với retrain | Trùng dự đoán với retrain | Recall `mitm` | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí so với retrain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | 0/5 | 99,70 % | 0,948 | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| Retrain từ đầu (chuẩn) | chuẩn | chuẩn | 0,893 | 0,9537 | 0,0677 | 0,9777 | 0,9830 | 1,00 |
| **Unlearn `shard_full`** | **5/5** | 100 % | 0,893 | 0,9537 | 0,0677 | 0,9777 | 0,9830 | 1,00 |
| Unlearn `shard_fixed` | 0/5 | 99,48 % | 0,908 | 0,9505 | 0,0773 | 0,9778 | 0,9801 | 0,50 |

**Xóa trọn loại `dos` (14,2 % dữ liệu)**

| Mô hình | Trùng bit với retrain | Trùng dự đoán với retrain | Recall `dos` | Macro-F1 | FPR | Recall | ROC-AUC | Chi phí so với retrain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original (chưa xóa) | 0/5 | 99,18 % | 0,561 | 0,9547 | 0,0695 | 0,9793 | 0,9823 | – |
| Retrain từ đầu (chuẩn) | chuẩn | chuẩn | 0,387 | 0,9494 | 0,0635 | 0,9722 | 0,9750 | 1,00 |
| **Unlearn `shard_full`** | **5/5** | 100 % | 0,387 | 0,9494 | 0,0635 | 0,9722 | 0,9750 | 1,00 |
| Unlearn `shard_fixed` | 0/5 | 99,51 % | 0,422 | 0,9476 | 0,0730 | 0,9737 | 0,9729 | 0,50 |

**Đọc các bảng:**
1. **`shard_full` luôn cho đúng model retrain,** với mọi kiểu xóa, nên mọi chỉ số trùng tuyệt đối.
2. **Chia shard chỉ rẻ hơn khi yêu cầu xóa khu trú.**
   - Xóa trọn 1 client chỉ tốn 0,18 lần retrain.
   - Xóa ngẫu nhiên hoặc xóa theo loại tấn công chạm cả 4 shard, nên `shard_full` tốn đúng bằng retrain.
   - Muốn rẻ hơn thì phải dùng `shard_fixed`, với giá là macro-F1 giảm khoảng 0,006–0,008 so với retrain.
3. **Khi chỉ một shard bị chạm (1 client), `shard_fixed` gần như bằng retrain** (macro-F1 0,9537 so với 0,9533) với chi phí 0,09 lần, vì 3/4 ensemble giữ nguyên.
4. **`shard_fixed` gần original hơn ở chính loại bị xóa** (recall `dos` 0,422 so với retrain 0,387; `mitm` 0,908 so với 0,893). Đây **không** phải dấu hiệu còn sót dữ liệu: các shard bị chạm của `shard_fixed` được train từ đầu trên dữ liệu không còn chứa `dos`/`mitm`. Khác biệt đến từ việc train ít vòng hơn. Giống bảng FU, "khoảng cách tới retrain" không đo được mức "đã quên"; bằng chứng đã xóa là cách xây dựng và phép so trùng bit.

## Thiết kế
- **Dữ liệu và model:** như C1/C2 và bảng FU. Ensemble 4 shard, 20 client (Dirichlet 0,5), cấu hình `standard`.
- **Mỗi điều kiện:** train lại ensemble từ đầu trên D \ F (chính là model mà unlearn chính xác phải bằng), rồi so với model original cùng seed.
- **Ngưỡng nhiễu (`noise`):** hai model train trên cùng toàn bộ dữ liệu, khác seed. Đây là mức khác biệt giữa hai model "hợp lệ như nhau"; một thay đổi chỉ đáng kể khi vượt mức này. Model retrain dùng cùng seed với original, nên ngưỡng nhiễu này là ngưỡng thận trọng (cao).
- **Ba kiểu xóa:**
  - ngẫu nhiên 1 / 5 / 10 / 25 / 50 % dòng train;
  - trọn 1 / 2 / 5 client;
  - trọn từng loại tấn công (9 loại, lấy từ `metadata.csv`).
- **Đo lường:**
  - Utility đo trên calibration, ngưỡng Youden chọn lại trên validation cho từng model.
  - Recall của từng loại tấn công đo trên calibration. Riêng loại có ít hơn 100 dòng trên calibration (`backdoor`, `ransomware`) thì đo trên validation.
- **Không nạp tập test.**

## Kết quả
Mỗi ô là trung bình [nhỏ nhất, lớn nhất] qua 5 seed. "Trùng dự đoán" là tỉ lệ dòng calibration có nhãn dự đoán trùng với original.

**Xóa ngẫu nhiên và xóa theo client**

| Điều kiện | % train bị xóa | Trùng dự đoán | Δ macro-F1 | Δ ROC-AUC | Chi phí unlearn chính xác / retrain toàn bộ |
|---|---:|---:|---:|---:|---:|
| Nhiễu (khác seed) | 0 | 99,78 % [99,72; 99,86] | +0,0002 [−0,0004; +0,0010] | +0,0001 [−0,0014; +0,0015] | – |
| Ngẫu nhiên 1 % | 1 | 99,63 % | +0,0019 | +0,0001 | 1,00 |
| Ngẫu nhiên 5 % | 5 | 99,77 % | −0,0001 | −0,0001 | 1,00 |
| Ngẫu nhiên 10 % | 10 | 99,68 % | +0,0002 | −0,0010 | 1,00 |
| Ngẫu nhiên 25 % | 25 | 99,67 % | −0,0011 [−0,0024; −0,0000] | **−0,0033 [−0,0045; −0,0018]** | 1,00 |
| **Ngẫu nhiên 50 %** | 50 | **99,06 % [98,44; 99,58]** | **−0,0097 [−0,0175; −0,0043]** | **−0,0065 [−0,0143; −0,0040]** | 1,00 |
| 1 client | 7,4 | 99,63 % | −0,0014 | −0,0015 | 0,18 |
| 2 client | 6,9 | 99,66 % | +0,0004 | −0,0019 | 0,35 |
| 5 client | 34,2 | 99,49 % | −0,0028 | −0,0041 | 0,78 |

**Xóa trọn một loại tấn công: recall của chính loại đó**

| Loại | % train bị xóa | Đo trên (số dòng) | Recall original | Recall sau khi xóa | Δ recall | Nhiễu (\|Δ\| lớn nhất) |
|---|---:|---|---:|---:|---:|---:|
| **`dos`** | 14,2 | calibration (550) | 0,562 | 0,387 | **−0,174 [−0,189; −0,162]** | 0,016 |
| **`mitm`** | **0,23** (268 dòng) | calibration (261) | 0,948 | 0,894 | **−0,054 [−0,130; −0,012]** | 0,031 |
| `backdoor` | 16,3 | validation (34) | 0,935 | 0,888 | −0,047 [−0,088; +0,029] | 0,029 |
| **`xss`** | 8,1 | calibration (1.874) | 0,997 | 0,982 | **−0,016 [−0,029; −0,003]** | 0,0005 |
| `ddos` | 5,1 | calibration (2.688) | 0,994 | 0,987 | −0,007 [−0,011; −0,002] | 0,002 |
| `password` | 4,3 | calibration (3.533) | 0,997 | 0,997 | −0,001 | 0,001 |
| `scanning` | 14,5 | calibration (1.151) | 0,997 | 0,996 | −0,000 | 0,000 |
| `injection` | 4,5 | calibration (4.640) | 0,998 | 0,998 | +0,000 | 0,000 |
| `ransomware` | 12,9 | validation (28) | 0,000 | 0,000 | 0 | 0 |

Ngay cả khi recall của một loại giảm mạnh, các chỉ số tổng vẫn chỉ đổi rất ít. Xóa `dos` làm recall của `dos` giảm 17 điểm phần trăm, nhưng macro-F1 chỉ giảm 0,005 và ROC-AUC giảm 0,007. Xóa `mitm` làm macro-F1 giảm 0,001.

## Trả lời câu hỏi
1. **Xóa ngẫu nhiên phải tới khoảng 25–50 % tập train thì hành vi model mới đổi.**
   - Từ 1 % đến 10 %: mọi chỉ số nằm trong mức nhiễu của seed.
   - Ở 25 %: ROC-AUC bắt đầu giảm nhất quán ở cả 5 seed, nhưng chỉ khoảng 0,003.
   - Ở 50 %: thay đổi rõ ràng. Trùng dự đoán xuống dưới mức nhiễu, macro-F1 giảm khoảng 0,01.

   Lý do: phần dữ liệu còn lại mang cùng thông tin với phần bị xóa. Điều này cũng giải thích kết quả của bảng FU, nơi xóa khoảng 6 % không đo được gì.
2. **Điều quyết định là dữ liệu bị xóa có thông tin riêng hay không, không phải số lượng.**
   - Xóa 268 dòng `mitm` (0,23 %) làm recall của `mitm` giảm trung bình 5,4 điểm phần trăm, vượt mức nhiễu (3,1). Riêng một seed chỉ giảm 1,2 điểm.
   - Trên chính các dòng đã xóa, dự đoán thay đổi nhiều nhất trong mọi điều kiện: MAE của P(attack) trên F là 0,026, gấp khoảng 6 lần mức của xóa ngẫu nhiên 50 % (0,0045).
   - Xóa `dos` (14 %) làm recall của `dos` giảm 17 điểm phần trăm, gấp khoảng 10 lần mức nhiễu.
   - Ngược lại, xóa `scanning` (14,5 %), `injection` hay `password` gần như không đổi gì. Model vẫn nhận ra các loại này nhờ đặc trưng chung với các loại tấn công khác, hoặc vì chúng rất dễ tách.
3. **Chỉ số tổng che mất tác động.** Một yêu cầu xóa có thể làm model mất khả năng phát hiện cả một loại tấn công, trong khi macro-F1 tổng chỉ giảm dưới 0,005. Muốn thấy hành vi thay đổi thì phải đo **theo từng loại**, hoặc đo trên chính dữ liệu đã xóa.
4. **Hệ quả về chi phí cho unlearn theo shard.**
   - Xóa ngẫu nhiên (từ 1 %) và xóa theo loại tấn công đều chạm cả 4 shard. Khi đó chi phí unlearn chính xác **bằng retrain toàn bộ** (tỉ lệ 1,00).
   - Chia shard chỉ tiết kiệm khi yêu cầu khu trú trong vài client: 1 client tốn 0,18 lần retrain toàn bộ, 2 client tốn 0,35 lần. Các chuỗi yêu cầu của đề tài (mỗi yêu cầu thuộc một client) nằm trong trường hợp này.
   - Khóa luận nên nêu rõ: lợi thế 3,4 lần của bảng FU phụ thuộc vào việc yêu cầu khu trú.

## Lưu ý và giới hạn
- **Đây là thí nghiệm khám phá.** Có 5 seed, và mỗi ô báo khoảng nhỏ nhất–lớn nhất, không phải khoảng tin cậy.
- **Recall của `backdoor` và `ransomware`** đo trên validation với rất ít dòng (34 và 28). Validation cũng là tập dùng để chọn ngưỡng.
- **Phát hiện phụ:** model original **không phát hiện được dòng `ransomware` nào** trong 28 dòng trên validation (recall 0 ở mọi seed). Vì dữ liệu chia theo connected component, `ransomware` hầu như không có trên calibration (2 dòng). Đây là điểm yếu sẵn có của bộ phát hiện, không liên quan tới unlearn. Chưa kiểm tra sâu hơn.
- **Xóa theo client và theo loại** giữ nguyên cấu trúc shard (không áp luật gộp shard). Kết quả hành vi không phụ thuộc điều này, nhưng chi phí thực của unlearner có thể khác khi có gộp shard.
- **Model đơn (không chia shard) chưa được kiểm tra.** Ensemble 4 model có thể "ổn định" hơn một model đơn.
