# B1: Immediate-Fixed (luôn chạy `shard_fixed`, không dùng twin để quyết định)

Chốt ngày 2026-12-01, trước lần chạy chính. Smoke chỉ để kiểm tra đường ống, không phải bằng chứng.

## Câu hỏi
- Trong C1/C2, `immediate` và `edf` chọn shard và gom yêu cầu giống hệt nhau ([orchestration.py:201-203](../src/dt/orchestration.py#L201-L203)). Khác biệt duy nhất: `edf` hỏi twin và hạ xuống `shard_fixed` khi `shard_full` không vừa ngân sách hoặc deadline ([orchestration.py:216-219](../src/dt/orchestration.py#L216-L219)).
- Chênh `edf` − `immediate` = +4,94 yêu cầu/block ([dt_orchestration_results.md](dt_orchestration_results.md)) gộp hai thứ:
  - được phép chạy 10 vòng;
  - twin chọn lúc nào chạy 10 vòng.
- B1 thêm arm luôn hạ xuống Fixed và không dùng twin, để tách hai thứ đó.

## Arm (4 arm, xen kẽ trong cùng block)
| Arm | Khi nào chạy `shard_fixed` | Ghi chú |
|---|---|---|
| `immediate_fixed` | luôn luôn | Mới. Giống `immediate` từng bước, chỉ khác chính sách. Vẫn hỏi twin để ghi log, và twin vẫn học từ công việc đã chạy (như các baseline khác), nhưng dự báo không đổi quyết định nào. |
| `immediate` | không bao giờ | Như C1/C2. |
| `edf` | khi twin dự báo Full không vừa | Như C1/C2. |
| `dt_queue` | do bộ lập kế hoạch chọn | Như C1/C2. |

## Thiết kế
- **Runner:** [scripts/b1/run_b1.py](../scripts/b1/run_b1.py) là runner C1/C2 (`scripts/dt/run_orchestration.py`, không sửa) cộng thêm arm `immediate_fixed`.
  - Arm được vá vào trong chính tiến trình chạy. `src/` và `scripts/dt/` không đổi, nên khóa hash của C1/C2, độ nhạy và concentrated vẫn giữ nguyên.
  - Khóa của B1 hash thêm `scripts/b1/*.py`.
- **Cấu hình:** [configs/b1_immediate_fixed.json](../configs/b1_immediate_fixed.json) giống [configs/dt_orchestration.json](../configs/dt_orchestration.json), trừ các khóa sau:
  - seed train **78042, 78043, 78044** (chưa dùng ở đâu); `stream_seed_base` 88000; `stress_seed` 98000;
  - họ `spread`, `proportional`, `concentrated`;
  - 4 arm như bảng trên.
- **Cỡ thiết kế:** 3 seed × 3 họ × 3 mức tải × 3 môi trường = **81 block, 324 chuỗi**.
  - Thứ tự arm xoay vòng theo chỉ số block.
  - Ngân sách B = 0,75 F, deadline D = 1,5 F, K = 12, ngưỡng Youden trên validation, utility đo trên calibration. Test không được mở.
- **Tính chính xác:** như C1/C2. Mọi thao tác phải `exact` và `structure_ok`, cuối mỗi chuỗi phải `verify_bit_exact`, mọi arm trong một block phải còn cùng số dòng. Sai một điều kiện thì runner dừng.
- **Smoke:** [configs/b1_immediate_fixed_smoke.json](../configs/b1_immediate_fixed_smoke.json): seed 7, `spread` và `concentrated`, tải 0,2 F, `jitter_bandwidth`, 2 block.

## Thước đo và phép kiểm (cố định khi chốt)
- **Thước đo chính J:** số yêu cầu thành công đồng thời mỗi block, định nghĩa như C1/C2.
- **B1-J:** với X ∈ {`edf`, `dt_queue`}:
  - d = X − `immediate_fixed` theo block;
  - Wilcoxon signed-rank hai phía, Holm trên 2 phép so, α = 0,05;
  - kết luận "X cao hơn" hoặc "`immediate_fixed` cao hơn" khi p Holm < 0,05, còn lại là "không phát hiện được".
- **B1-Q:** như B1-J, nhưng trên macro-F1 calibration của mô hình cuối chuỗi.
- **Mô tả (không kiểm định):**
  - FPR calibration và bảng theo arm;
  - kết cục từng yêu cầu: thành công, chỉ trễ, chỉ vượt ngân sách, cả hai;
  - chênh J theo họ, mức tải và môi trường;
  - các cặp `dt_queue` − `edf`, `edf` − `immediate`, `immediate_fixed` − `immediate`. Đây là lần chạy mới trên seed mới, chỉ để đặt cạnh C1/C2, không phải kiểm định lại C1.
- **Khoảng tin cậy:** mọi trung bình có khoảng tin cậy bootstrap 95 % theo block (10.000 lần lấy mẫu, seed 1).
- **Cỡ mẫu:**
  - Độ lệch chuẩn của `dt_queue` − `edf` ở C1/C2 là 1,34 yêu cầu/block.
  - Với 81 block, α hai phía 0,025 (trường hợp xấu nhất của Holm) và power 0,8, chênh nhỏ nhất phát hiện được khoảng (2,24 + 0,84) · 1,34 / √81 ≈ 0,46 yêu cầu/block.
- **Bộ phân tích:** [scripts/b1/analyze_b1.py](../scripts/b1/analyze_b1.py). Nó audit lại từ log sự kiện bằng `audit_arm` của C1/C2 trước khi tính.

## Dự đoán ghi trước khi chạy
1. **J:** `immediate_fixed` ≥ `edf` ở phần lớn block, vì:
   - thứ tự phục vụ giống nhau;
   - Fixed luôn nhanh hơn Full;
   - nếu Full vừa ngân sách thì Fixed chắc chắn cũng vừa.

   `immediate_fixed` chỉ có thể thua khi stress làm một yêu cầu Fixed đơn lẻ vượt 0,75 F. Khi đó các arm chạy chậm hơn gom được batch lớn hơn nên có ngân sách gộp lớn hơn, và `dt_queue` còn chủ động chờ để gộp. Kết cục "chỉ vượt ngân sách" theo môi trường sẽ cho biết điều này có xảy ra hay không.
2. **F1:** `immediate_fixed` < `edf` và `dt_queue`, vì mọi shard có yêu cầu xóa đều kết thúc ở 10 vòng. Độ lớn chưa biết trước. Ở C1/C2, các arm full/fixed (khoảng 55 % yêu cầu chạy Fixed) thấp hơn các arm luôn Full 0,005.
3. **Cách đọc:**
   - **B1-J không phát hiện được hoặc `immediate_fixed` cao hơn, và B1-Q cho X cao hơn:** đóng góp của twin là chất lượng ở cùng mức J. Viết thành cặp (J, F1).
   - **B1-J cho X cao hơn:** twin có đóng góp vào J.
   - **Cả B1-J và B1-Q đều không phát hiện được:** trong cấu hình này, twin không có đóng góp đo được trên cả hai mặt.

## Không được tuyên bố
- Mọi mục trong bảng "Không được tuyên bố" của [dt_orchestration_plan.md](dt_orchestration_plan.md).
- Kết quả ở B, D, K hoặc S khác.
- Các cặp mô tả không phải là kiểm định lại C1 hay C2.

## Lệnh chạy
```powershell
python -m unittest discover -s tests -p "test_b1.py" -v
python scripts/b1/run_b1.py runs/b1_smoke --config configs/b1_immediate_fixed_smoke.json --plan docs/b1_immediate_fixed_plan.md
python scripts/b1/analyze_b1.py runs/b1_smoke --smoke
python scripts/b1/run_b1.py results/b1_immediate_fixed --config configs/b1_immediate_fixed.json --plan docs/b1_immediate_fixed_plan.md
python scripts/b1/analyze_b1.py results/b1_immediate_fixed
```
Thêm `--resume` vào lệnh chạy để tiếp tục sau gián đoạn, với cùng cấu hình và code. Block dở dang phải được chuyển đi trước; runner không ghi đè.
