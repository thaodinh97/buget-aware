# Thiết kế mức 2: điều phối unlearn trên cụm phân tán thật (AWS, một region)

**Trạng thái:** bản thiết kế, viết ngày 2026-11-21. Chưa có code và chưa chốt protocol. Protocol chốt sẽ là một tài liệu riêng (`docs/dt_dist_plan.md`), viết sau pha 2. Phần "Nháp thí nghiệm" bên dưới là bản nháp, còn có thể đổi trước khi chốt.

Viết sau khi đã xem kết quả C1/C2 ([dt_orchestration_results.md](dt_orchestration_results.md)). Kết quả đó là dữ liệu phát triển của thiết kế này.

## 1. Vì sao cần mức 2

C1/C2 có ba giới hạn ảnh hưởng trực tiếp tới câu hỏi chính:

| Giới hạn của C1/C2 | Hệ quả |
|---|---|
| Một máy, 20 client chạy **lần lượt** trong một tiến trình | Thời gian một vòng bằng **tổng** thời gian các client. FL thật train song song, nên thời gian vòng bằng thời gian của **client chậm nhất** cộng phần server. Cấu trúc chi phí mà twin học vì vậy khác với hệ thống thật |
| Stress là `time.sleep` cộng thêm vào thời gian client | Không có CPU bị bóp thật, không có TCP thật. Twin học một độ trễ "sạch" hơn thực tế |
| Chuỗi 12 yêu cầu | Hàng chờ không kịp dài ra. Dấu hiệu duy nhất `dt_queue` hơn EDF xuất hiện ở tải 0,2 F có stress (khám phá sau khi xem, chưa kiểm định) |

Mức 2 thay đổi bốn điểm:
1. **Mỗi client là một máy EC2 riêng.** Coordinator gọi client qua HTTP trong một VPC.
2. **Client train song song.** Thời gian vòng được đo đúng như nó xảy ra trên hệ thống thật.
3. **Stress tác động lên hệ thống thật:** bóp CPU bằng cgroup (`docker update --cpus`) và giới hạn băng thông bằng `tc`. Không dùng `sleep`.
4. **Chuỗi dài hơn ở tải cao:** 36 yêu cầu, tải 0,2 F.

**Kích thước client chênh nhau rất lớn**, từ 85 đến 29.317 dòng (partition 42, tổng 114.284 dòng). Khi các client train song song, thời gian vòng của shard chứa client lớn nhất gần như chỉ do client đó quyết định. Dự báo "tỉ lệ với tổng số dòng" (`rows_ewma`) sai về cấu trúc trong trường hợp này. Đây là lý do có giả thuyết H2 ở mục 6.

## 2. Kiến trúc

```
                         VPC, 1 region, 1 AZ, private subnet
 ┌─────────────────────────────────────┐
 │ coordinator (c6i.xlarge)            │      HTTP :8080 (train)  ┌───────────────────────────┐
 │  runner + controller + twin         │ ───────────────────────▶ │ worker c (c6i.large) × 20 │
 │  tổng hợp FedAvg, chọn ngưỡng       │ ◀─────────────────────── │  container worker :8080   │
 │  audit: retrain tham chiếu tại chỗ  │      HTTP :8081 (stress) │  stress agent :8081       │
 │  ghi kết quả                        │ ───────────────────────▶ │  chỉ giữ partition của c  │
 └─────────────────────────────────────┘                          └───────────────────────────┘
          │  image: ECR (bản CPU)    partition và kết quả: S3 riêng tư
```

| Thành phần | Chạy ở đâu | Việc làm |
|---|---|---|
| Runner, controller, twin | coordinator | Như C1/C2: vòng lặp thời gian thực, quyết định dựa trên tín hiệu chi phí, chọn ngưỡng sau mỗi thao tác |
| Worker | mỗi client một máy | Giữ partition của client, train cục bộ theo yêu cầu, trả bản cập nhật |
| Stress agent | mỗi máy worker | Nhận lịch stress của arm, áp lên container (CPU) và card mạng (băng thông), ghi nhật ký thời điểm áp |
| Retrain tham chiếu | coordinator | Sau mỗi arm, train lại tuần tự tại chỗ để kiểm tra khớp từng bit, xem mục 4 |

- **Vị trí dữ liệu:** worker chỉ giữ partition của client mình, được xuất kèm chỉ số dòng toàn cục và sha256. Coordinator giữ toàn bộ dữ liệu train, nhưng **chỉ để audit**, tức là retrain tham chiếu. Validation và calibration nằm ở coordinator như trước. Mọi quyết định điều phối chỉ dùng tín hiệu chi phí (mệnh đề về tính chính xác ở C1/C2 vẫn áp dụng).
- **Đo thời gian:** latency, deadline, thời gian vòng và thời gian phục vụ đều đo bằng `perf_counter` trên coordinator. Worker chỉ báo **khoảng thời gian** tính toán đo tại chỗ. Vì vậy **không cần đồng bộ đồng hồ** giữa các máy.
- **Dung lượng truyền:** model có khoảng 5.100 tham số, tức khoảng 20 KB mỗi chiều, mỗi client, mỗi vòng. Trong cùng một AZ, thời gian truyền dưới 1 ms, nhỏ so với phần tính toán. Ở 5 Mbit/s, phần truyền thành khoảng 64 ms mỗi vòng mỗi client, đủ lớn để stress băng thông có tác dụng.
- **Thiết bị: CPU, không dùng GPU.** Đo ngày 2026-11-21 trên laptop của đồ án: một vòng train cục bộ (2 epoch, batch 512, model 45→64→32→2), trung vị của 7 lần sau khi khởi động.

  | Kích thước client | CPU (2 thread) | GPU RTX 3050 Laptop | GPU / CPU |
  |---:|---:|---:|---:|
  | 29.317 dòng | 791 ms | 1062 ms | 1,34 |
  | 4.768 dòng | 108 ms | 161 ms | 1,50 |
  | 85 dòng | 10 ms | 32 ms | 3,06 |

  Với model nhỏ như vậy, chi phí khởi chạy kernel và đồng bộ ở mỗi bước lớn hơn phần tính toán, nên GPU chậm hơn CPU. Ngoài ra:
  - Máy GPU trên AWS đắt hơn nhiều lần, và tài khoản mới thường phải xin tăng quota mới dùng được.
  - Muốn khớp từng bit thì mọi máy phải cùng GPU, cùng driver và cùng phiên bản CUDA.
  - Client IoT hay thiết bị biên thật thường không có GPU.

  GPU chỉ đáng xét khi đổi sang một model lớn hơn nhiều.

## 3. Thay đổi code

**Nguyên tắc:** chỉ thêm file mới, không sửa file nào trong `src/` hay `scripts/dt/`. Lock của C1/C2 băm các file đó, và bộ phân tích C1/C2 phải chạy lại được.

| File mới | Vai trò | Dựa trên |
|---|---|---|
| `src/fl/remote.py` | `RemoteWorker`, `fedavg_parallel`, `parallel_rounds()`, bộ ghi RPC | `scripts/shard/shard_rpc.py` (`Remote`), `src/fl/distributed.py` |
| `src/dt/parallel_twin.py` | `ParallelServiceTwin`: twin cho vòng song song | `src/dt/predictive.py`, `src/dt/planner.py` |
| `scripts/dist/worker.py` | HTTP worker bản CPU: `/health`, `/info`, `/rows`, `/train` | `shard_rpc.serve` |
| `scripts/dist/stress_agent.py` | Agent trên máy worker: `/schedule`, áp `docker update --cpus` và `tc` | `src/dt/stress.py` (lịch), `condition_at` |
| `scripts/dist/run_dist_orchestration.py` | Runner: preflight, fit từ xa, chạy các arm, audit, lock | `scripts/dt/run_orchestration.py` |
| `scripts/dist/analyze_dist.py` | Phân tích theo protocol mới | import `holm`, `wilcoxon`, `bootstrap_ci`, `audit_arm` từ `analyze_orchestration.py` |
| `Dockerfile.cpu` | Image CPU (wheel torch CPU, cùng phiên bản 2.6.0) | `Dockerfile` |
| `infra/aws/*` | Build và đẩy image lên ECR, dựng cụm, ghi `cluster.json`, gỡ cụm, cảnh báo ngân sách | mới |
| `compose.dist-local.yaml` | Chạy cả cụm trên laptop (kiểm tra chức năng, không đo thời gian) | `compose.shard-rpc.yaml` |
| `tests/test_dist_remote.py` | Test, xem mục 3.6 | mới |

### 3.1 Vòng song song mà vẫn khớp từng bit

- `fedavg_parallel(initial, workers, config, rounds, seed, observer=None)` có **cùng chữ ký** với `fedavg` trong `src/fl/fedavg_core.py`.
  - Hàm gửi yêu cầu train tới mọi worker cùng lúc (`ThreadPoolExecutor`), với đúng seed như bản tuần tự: `seed + round·10000 + client·100`.
  - Kết quả được **xếp lại theo thứ tự worker** trước khi gọi `aggregate`, nên phép cộng có cùng thứ tự và cho cùng từng bit.
- `parallel_rounds()` là context manager. Trong phạm vi của nó, tên `fedavg` trong `src.fu.shard_exact` và `src.fu.shard_cost` được thay bằng `fedavg_parallel`; ra khỏi phạm vi thì trả lại như cũ. Không file cũ nào bị sửa.
  - Một hook chính thức trong `fedavg_core` sẽ gọn hơn, nhưng làm đổi hash của C1/C2. Việc đó để lại cho một lần refactor sau.
- Test bắt buộc: `fedavg_parallel` với worker cục bộ cho trọng số trùng từng bit với `fedavg` tuần tự, qua nhiều vòng và nhiều seed.

### 3.2 Worker từ xa với yêu cầu xóa mẫu

Prototype RPC chỉ xử lý xóa cả client, nên tập dòng của mỗi client là cố định. Với xóa mẫu, tập dòng thay đổi sau mỗi thao tác. Thiết kế xử lý như sau:

- `factory(c, rows)` được `_Trainer` gọi **mỗi lần train lại**. `RemoteWorker.__init__` gửi `POST /rows` một lần, mang danh sách chỉ số dòng **đúng thứ tự** của `rows`. Thứ tự quan trọng vì `batches` hoán vị theo vị trí.
- Worker ánh xạ chỉ số toàn cục sang chỉ số trong partition của nó, rồi trả về `version = sha256(rows)`.
- Mỗi lệnh `/train` mang `version`. Worker từ chối nếu `version` không khớp. Mỗi vòng chỉ gửi model, không gửi lại danh sách dòng.
- Worker chạy `torch.use_deterministic_algorithms(True)` và `set_num_threads(2)`.
- Worker **train khởi động một lần** trước khi báo healthy, vì lượt train đầu tiên của một tiến trình đôi khi lệch ở bit cuối (xem `check_startup_determinism.py`).

### 3.3 Bản ghi chi phí cho vòng song song

`CostMeter` tính phần server bằng `wall − tổng compute`, tức là giả định chạy tuần tự. Với vòng song song, công thức này cho kết quả gần 0, nên sai. `RemoteWorker` ghi thêm cho mỗi lần gọi: `compute_seconds` (đo ở worker), `rpc_seconds` (đo ở coordinator) và số byte hai chiều. Từ đó:

- phần mạng và đóng gói của client c: `net_c = rpc_c − compute_c`;
- phần server của vòng: `wall − max_c rpc_c`.

Hàm `execute` trả thêm `rpc_records` của thao tác vừa chạy. Twin đọc trường này trong `observe`. Ngân sách vẫn tính trên **thời gian vòng thật** (`wall_seconds`), và giờ đó là thời gian của vòng song song.

### 3.4 Twin cho vòng song song

`ParallelServiceTwin` giữ đúng giao diện `forecast(shard, batch, rounds)` và `observe(shard, result, predicted, service_seconds)` của `ServiceTwin`. Nhờ vậy `orchestration.queue_run` và `baseline_run` dùng lại được mà không phải sửa.

- **Dự báo cấu trúc song song:** `R × (max_c (rate_c · n_c + net_c) + server)`. Trong đó `rate_c` là số giây tính toán trên mỗi dòng mỗi vòng của client c, còn `net_c` và `server` được cập nhật bằng EWMA sau mỗi thao tác.
- **Bốn bộ dự báo** như `ServiceTwin`:
  - cấu trúc song song EWMA 0,3;
  - cấu trúc song song EWMA 1;
  - `last_shard`, giữ nguyên;
  - `rows_ewma`, giữ nguyên.

  Trọng số giữa bốn bộ, biên an toàn và mô hình overhead giữ như cũ.
- Bản ablation `rows_queue` chỉ dùng `rows_ewma`, như ở C1/C2.

### 3.5 Stress thật có kiểm soát

| Môi trường | Cách tạo | Lịch (theo seed, giống nhau giữa các arm) |
|---|---|---|
| `none` | Không stress | — |
| `cpu_gradual` | `docker update --cpus` trên container worker: 2,0 → 0,5, tức chậm tối đa khoảng 4 lần | Mỗi shard một client, chậm dần trong khoảng 20–80 % thời gian chuỗi, như `gradual_clients` |
| `netem_jitter` | `tc` giới hạn tốc độ chiều đi trên card mạng, chiều về qua `ifb` | Từ 20 % thời gian chuỗi, mỗi giây đổi ngẫu nhiên trong khoảng 5–20 Mbit/s, như `jitter_bandwidth` |

- Đầu mỗi arm, coordinator gửi lịch và mốc bắt đầu cho từng agent. Agent áp lịch theo đồng hồ đơn điệu của máy mình và ghi lại thời điểm áp. Controller không bao giờ thấy lịch.
- **Khác C1/C2:** điều kiện thay đổi liên tục, kể cả giữa một thao tác. C1/C2 lấy điều kiện lúc thao tác bắt đầu rồi giữ nguyên suốt thao tác. Cách mới gần thực tế hơn.

### 3.6 Test (chạy trên laptop, không cần AWS)

1. `fedavg_parallel` khớp từng bit với `fedavg` (worker cục bộ chạy theo luồng).
2. `RemoteWorker` gọi worker thật trên localhost cho kết quả khớp từng bit với `ClientWorker`, cả sau khi `/rows` thay đổi.
3. `version` sai thì worker từ chối, và lỗi RPC làm thao tác dừng chứ không âm thầm thử lại.
4. `ParallelServiceTwin`: dự báo đúng công thức trên bản ghi giả; giao diện chạy được với `queue_run` và `baseline_run`.
5. Chuỗi 36 yêu cầu (`stream_requests` với `K = 36`) không làm client nào rỗng hay mất hẳn một lớp, trên mọi seed sẽ dùng.
6. Lịch stress tái lập theo seed. Agent ở chế độ chạy thử in ra đúng lệnh `docker` và `tc`.

## 4. Tính chính xác và tái lập

- **Cùng phần cứng và phần mềm:** coordinator và cả 20 worker dùng cùng họ máy `c6i` (cùng dòng CPU), cùng digest image, torch deterministic, 2 thread. Preflight đọc tên CPU và digest image qua `/info` và **từ chối chạy** nếu có máy khác. Mọi thông tin này được ghi vào lock.
- **Phép kiểm chính:** sau mỗi arm, coordinator train lại **tuần tự, tại chỗ** từng shard đang dùng, rồi so từng bit với model đang phục vụ. Đây là phép kiểm **xuyên máy**, mạnh hơn phép kiểm cùng máy của C1/C2.
- **Phương án dự phòng:** nếu pha 1 cho thấy kết quả lệch bit giữa các máy dù cùng phần cứng, phép kiểm chính chuyển thành retrain trên chính các worker đó. Phép này yếu hơn, chỉ chứng tỏ khớp trên cùng hệ thống. Quyết định được ghi vào plan **trước khi chốt**.
- **Lỗi RPC:** timeout hay lỗi bất kỳ làm block không hợp lệ. Block đó được chuyển đi nguyên vẹn, ghi vào `interruptions.json` và chạy lại từ đầu, tối đa 2 lần mỗi block. Không thử lại giữa vòng, vì như vậy làm sai số đo thời gian.

## 5. Nháp thí nghiệm (chưa chốt)

| Hạng mục | Nháp |
|---|---|
| Arm | `dt_queue` (đề xuất), `edf`, `rows_queue`, `immediate` |
| Mức tải | 0,2 F (F đo trên cụm, vòng song song) |
| Môi trường | `cpu_gradual`, `netem_jitter` (kiểm định); `none` (đối chứng, chỉ mô tả) |
| Họ chuỗi | `spread`, `proportional` |
| Chuỗi | 36 yêu cầu sample-level; B = 0,75 F, D = 1,5 F |
| Model và dữ liệu | Như C1/C2: dữ liệu `log1p`, partition 42, S = 4, cấu hình `standard`, ngưỡng `youden` chọn lại sau mỗi thao tác |
| Seed | Seed train mới 74042–74047, seed chuỗi 84000, seed stress 94000. Không trùng seed nào đã dùng |
| Thước đo chính | Số yêu cầu thành công đồng thời mỗi block, như C1/C2 |

**Giả thuyết:**
- **H1 (chính):** `dt_queue` > `edf` ở hai môi trường có stress. Hàng chờ dài và thời gian phục vụ nhiễu là chỗ lập kế hoạch thứ tự có thể có tác dụng.
- **H2 (chính):** `dt_queue` > `rows_queue` ở hai môi trường có stress. Khi thời gian vòng do client chậm nhất quyết định, twin có cấu trúc theo từng client phải dự báo tốt hơn dự báo theo tổng số dòng, và câu hỏi là điều đó có chuyển thành quyết định tốt hơn không.
- **S1 (phụ, lặp lại C1):** `dt_queue` > `immediate`.

**Phép kiểm:** Wilcoxon một phía theo block, Holm trên H1 và H2, α = 0,05. S1 kiểm riêng. Biên utility như C1/C2: −0,005 với `edf` và `rows_queue`, −0,02 với `immediate`. Mọi chuỗi phải chính xác.

**Mô tả:** kết quả ở `none`; sai số dự báo của từng twin; thành phần thời gian vòng (tính toán của client chậm nhất, mạng, server); mức stress thực đạt so với mục tiêu.

**Cỡ mẫu (giả định, sẽ đo lại ở pha 2):**
- Ở C1/C2, độ lệch chuẩn của chênh lệch theo block là khoảng 1,34 với 12 yêu cầu. Giả định nó tăng theo căn bậc hai số yêu cầu, thì với 36 yêu cầu là khoảng 2,3.
- Với 24 block có stress (6 seed × 2 họ × 2 môi trường), α = 0,025 một phía (mức đầu tiên của Holm) và power 0,8, chênh nhỏ nhất phát hiện được là khoảng 2,8 · 2,3 · √(1,05/24) ≈ **1,35 yêu cầu/block**, tương đương khoảng 0,45 trên 12 yêu cầu.
- Dấu hiệu khám phá ở C1/C2 lớn hơn (khoảng 1,2–1,7 trên 12), nhưng các ước lượng khám phá thường bị phóng đại, nên cần dư như vậy.
- Thêm 12 block `none`, tổng cộng **36 block, 144 chuỗi**. Như ở C1/C2, sau pha 2 chỉ được đổi số seed.

## 6. Các pha, cổng go/no-go, thời gian và chi phí

| Pha | Việc | Thời gian | Chi phí AWS |
|---|---|---|---|
| 0. Phát triển tại chỗ | Code mục 3, test, chạy cả cụm trên laptop bằng `compose.dist-local.yaml` | 4–6 ngày | 0 |
| 1. Khả thi trên AWS | Dựng cụm, kiểm năm cổng G1–G5 bên dưới | khoảng 1 ngày | khoảng 5–10 USD |
| 2. Smoke (không phải bằng chứng) | 2 block: đo thời gian, ước lượng độ lệch chuẩn, chốt số seed | khoảng nửa ngày | khoảng 5 USD |
| 3. Chốt và chạy chính | Commit plan, cấu hình và code; runner ghi lock; chạy 36 block (ước tính thô 5–8 giờ) | khoảng 1 ngày | khoảng 15–25 USD |
| 4. Phân tích và gỡ cụm | Bộ phân tích, tài liệu kết quả, xóa máy và dữ liệu tạm | nửa ngày | — |

**Tổng cộng** khoảng 1,5–2,5 tuần công và khoảng 40–80 USD, đã tính dư cho các lần làm lại.
- Giá tham khảo theo giờ, cần kiểm tra lại trên bảng giá AWS: c6i.large khoảng 0,09–0,10 USD, c6i.xlarge khoảng 0,2 USD. Cả cụm khoảng 2 USD/giờ.
- Phí truyền dữ liệu không đáng kể.
- Dùng máy on-demand cho pha 2 và 3. Máy spot chỉ dùng cho pha 1, vì bị thu hồi giữa chừng sẽ làm hỏng block.

**Cổng pha 1** (đặt trước; trượt cổng nào thì dừng để sửa thiết kế, chưa chốt gì):

| Cổng | Điều kiện đạt |
|---|---|
| G1 | 20/20 worker healthy; tên CPU và digest image giống hệt nhau trên cả 21 máy |
| G2 | Fit từ xa (song song) khớp từng bit với retrain tuần tự tại coordinator trên cả 4 shard, và trên 5 thao tác unlearn. Trượt thì xét phương án dự phòng ở mục 4 |
| G3 | 0 lỗi RPC trên ít nhất 2.000 lần gọi; trung vị của `rpc − compute` không quá 10 % trung vị phần tính toán mỗi vòng |
| G4 | Stress đạt được như mục tiêu: hệ số chậm thực ở 2× và 4× lệch không quá ±20 %; thời gian truyền thực ở 5 và 20 Mbit/s lệch không quá ±25 % so với tính toán |
| G5 | Không stress: hệ số biến thiên của thời gian vòng không quá 15 % trên 100 vòng (kiểm tra máy hàng xóm gây nhiễu) |

## 7. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Lệch bit giữa các máy | Cổng G2 và phương án dự phòng ở mục 4, quyết định trước khi chốt |
| Mạng trong một region quá nhanh nên không ảnh hưởng | Dự kiến trước: phần mạng chỉ thành đáng kể ở `netem_jitter`. Tỉ trọng mạng trong thời gian vòng được báo ở phần mô tả |
| Máy hàng xóm trên cloud gây nhiễu | Dùng họ `c` (không burstable), cổng G5, ghép cặp trong block, xoay vòng thứ tự arm |
| Quên tắt máy, vượt chi phí | Gắn tag cho mọi tài nguyên, có script gỡ cụm, cảnh báo ngân sách 100 USD, user-data tự tắt máy sau 10 giờ |
| Bảo mật | Subnet riêng, worker không có IP công khai. Security group chỉ cho coordinator gọi cổng 8080/8081. Truy cập qua SSM. Bucket S3 riêng tư, dù ToN-IoT là dữ liệu công khai |
| H1 và H2 vẫn không đạt | Báo cáo nguyên trạng. Kết quả đó vẫn có ích: lập kế hoạch không có tác dụng ngay cả khi hệ thống phân tán và quá tải |
| Chậm tiến độ khóa luận | Pha 0 không tốn tiền và có thể dừng bất cứ lúc nào. Chỉ dựng cụm khi pha 0 đã xong |

## 8. Không được tuyên bố, kể cả khi đạt

| Không được tuyên bố | Lý do |
|---|---|
| Kết quả qua WAN, nhiều region, hay trên thiết bị IoT thật | Một AZ; c6i mạnh hơn nhiều so với thiết bị biên |
| Stress "tự nhiên" | Stress vẫn được tạo có kiểm soát (cgroup, `tc`), chỉ là tác động lên hệ thống thật |
| Kết quả ở cấu hình khác | Một coordinator, 20 client, S = 4, 36 yêu cầu, tải 0,2 F, B = 0,75 F, D = 1,5 F |
| Kết quả trên test | Test không mở |
| Ưu thế so với SISA hay ERASER gốc | Như C1/C2: chỉ là chiến lược theo tinh thần các công trình đó |

## 9. Các quyết định còn mở

1. Tài khoản AWS và nguồn tiền (tài khoản cá nhân, AWS Academy hay AWS Educate).
2. Region: đề xuất `ap-southeast-1`, gần Việt Nam để thao tác. Region không ảnh hưởng số đo vì cả cụm nằm trong một AZ.
3. Có giữ môi trường `none` không. Giữ thì tốn thêm 50 % thời gian chạy, đổi lại có một đối chứng.
4. Bốn arm như nháp, hay thêm `queue_edf_order` hoặc `lazy`. Mỗi arm thêm làm thời gian chạy tăng khoảng 25 %.
5. Một máy cho mỗi client như đề xuất, hay gộp 4 worker vào một máy 8 vCPU để dễ quản lý. Chi phí gần như bằng nhau, nhưng gộp máy thì kém tính phân tán hơn.
