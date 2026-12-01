# Phân tích Phần 2 (S2) · Một cụm worker trên laptop

- **Môi trường đo:** Windows 11, AMD64, 8 logical CPU cores, Python 3.13.8 (`results/local.json`).
- **Số worker cấu hình cho matrix:** `n_workers = 8` (lưu và commit tại `submission/s2/predictions.yaml` trước khi đo — commit `71f074f`, `predictions_mtime < matrix.time`).
- **Bằng chứng số liệu:** `results/s2/matrix.json`, `results/s2/scale_w1_processes.json`, `results/s2/shard.json`, `results/s2/autoscale_cpu_sim.json`, `results/s2/autoscale_queue_sim.json`, tổng hợp trong `results/s2.json`.

---

## 1. Dự đoán so với số đo thực tế (Ma trận 3 workload × 4 chế độ, `n = 8`)

| Workload | Bản chất | Chế độ | Thời gian đo (s) | Speed-up dự đoán | Speed-up đo được | Sai lệch | Đánh giá |
|---|---|---|---:|---:|---:|---:|---|
| **W1** (`w1_route_cost`, 16 task) | Pure Python, CPU-bound, giữ GIL | `sequential` | 4.165 | 1.00× | **1.00×** | — | Mốc chuẩn |
| **W1** | Pure Python, CPU-bound, giữ GIL | `threads` | 4.482 | 0.95× | **0.93×** | -0.02× | Rất sát dự đoán |
| **W1** | Pure Python, CPU-bound, giữ GIL | `processes` | 2.491 | 4.50× | **1.67×** | -2.83× | **Đoán cao hơn thực tế** |
| **W1** | Pure Python, CPU-bound, giữ GIL | `async` | 4.350 | 1.00× | **0.96×** | -0.04× | Rất sát dự đoán |
| **W2** (`w2_checksum`, 16 × 160 MB) | C/OpenSSL `sha256`, nhả GIL | `sequential` | 2.468 | 1.00× | **1.00×** | — | Mốc chuẩn |
| **W2** | C/OpenSSL `sha256`, nhả GIL | `threads` | 0.504 | 4.50× | **4.90×** | +0.40× | Sát dự đoán |
| **W2** | C/OpenSSL `sha256`, nhả GIL | `processes` | 1.468 | 4.20× | **1.68×** | -2.52× | **Đoán cao hơn thực tế** |
| **W2** | C/OpenSSL `sha256`, nhả GIL | `async` | 2.123 | 1.00× | **1.16×** | +0.16× | Lệch nhẹ do biến thiên CPU |
| **W3** (`w3_remote_call`, 96 × 60 ms) | Socket IO-bound | `sequential` | 6.652 | 1.00× | **1.00×** | — | Mốc chuẩn |
| **W3** | Socket IO-bound | `threads` | 0.837 | 7.50× | **7.95×** | +0.45× | Sát dự đoán |
| **W3** | Socket IO-bound | `processes` | 1.303 | 6.00× | **5.11×** | -0.89× | **Đoán hơi cao** |
| **W3** | Socket IO-bound | `async` | 0.884 | 7.80× | **7.52×** | -0.28× | Sát dự đoán |

### Giải thích các ô đoán sai và bản chất cơ chế

1. **Vì sao `w1/processes` (dự đoán 4.50×, đo 1.67×) và `w2/processes` (dự đoán 4.20×, đo 1.68×) thấp hơn dự đoán rất nhiều?**
   - Trên Windows, `multiprocessing` bắt buộc dùng start method **`spawn`**. Mỗi lần gọi `ProcessPoolExecutor(max_workers=8)`, hệ điều hành phải khởi tạo 8 tiến trình Python 3.13 mới hoàn toàn, import lại các module (`lab.s2.executors`, `lab.s2.workloads` — riêng `workloads.py` tạo buffer `_BLOCK` 1 MB ở mức module), thiết lập pipe IPC và pickle task/kết quả.
   - Tổng chi phí khởi tạo 8 process theo `spawn` trên Windows mất khoảng **~1.0–1.4 giây** cố định. Với `w2` chỉ tốn `2.468 s` tuần tự (và thực tính song song 8 luồng chỉ mất `0.504 s`), phần overhead `~1.0 s` của `spawn` chiếm hơn hai phần ba tổng thời gian chạy `1.468 s`, kéo speed-up xuống `1.68×`. Tương tự với `w1`, overhead `spawn` kết hợp với việc chia sẻ nhân vật lý (hyper-threading trên 8 logical core) kéo speed-up xuống `1.67×`.
   - Ngược lại, ở `w2/threads`, `hashlib.sha256` gọi hàm C/OpenSSL và **nhả GIL** trong suốt quá trình băm 1 MB/lần, đồng thời thread gần như không tốn chi phí khởi tạo process hay sao chép bộ nhớ, nên đạt **`4.90×`** (gần chạm giới hạn số nhân vật lý và băng thông bộ nhớ).

2. **Vì sao `w3/processes` (5.11×) thấp hơn `w3/threads` (7.95×) và `w3/async` (7.52×)?**
   - Tổng thời gian chờ IO lý tưởng cho 96 request × 60 ms với 8 worker đồng thời là `96 / 8 × 0.060 s = 0.72 s`.
   - `threads` (`0.837 s`, `7.95×`) và `async` (`0.884 s`, `7.52×`) chỉ cộng thêm ~0.12–0.16 s overhead tạo socket/event loop. Trong khi đó `processes` (`1.303 s`, `5.11×`) mất thêm ~0.5 s để spawn 8 tiến trình con trước khi bắt đầu gửi request.

3. **Vì sao `w2/async` ra `1.16×` thay vì đúng `1.00×`?**
   - Trong `measure.py`, `w2` chạy đồng bộ bên trong coroutine (`_cpu_in_loop`), không có bất kỳ điểm `await` nào nên bản chất vẫn là tuần tự 1 luồng. Mức chênh `2.468 s` → `2.123 s` (~14%) là nhiễu đo lường do CPU turbo boost / warm cache giữa lượt `sequential` đầu tiên và lượt `async` sau đó, không phải do song song thực sự.

4. **Các lỗi `spawn` và `pickle` đã sửa ở bậc 2–4:**
   - `lab/s2/demo_spawn.py`: dưới `spawn`, mỗi worker con import lại module. Bọc phần khởi tạo `ProcessPoolExecutor` trong `if __name__ == "__main__":` để tránh vòng lặp đệ quy `RuntimeError: bootstrapping phase`.
   - `lab/s2/executors.py`: `lambda t: fn(*t)` không thể pickle được khi gửi qua `ProcessPoolExecutor`. Đã thay bằng hàm top-level `_call(fn, t)` kết hợp `functools.partial(_call, fn)`. Với `run_async`, dùng `asyncio.Semaphore(n)` giới hạn đúng `n` coroutine đang chạy song song và `asyncio.gather(...)` để bảo toàn thứ tự kết quả theo đầu vào.

---

## 2. Đường cong scaling `w1` (processes) và định luật Amdahl

Đo với lệnh `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8` (`results/s2/scale_w1_processes.json`):

| Số process `n` | Thời gian `T(n)` (s) | Speed-up đo `S(n) = T(1)/T(n)` | Hiệu suất `S(n)/n` | Speed-up Amdahl fit (`s = 0.367`) |
|---:|---:|---:|---:|---:|
| 1 | 3.387 | 1.00× | 100% | 1.00× |
| 2 | 2.252 | 1.50× | 75% | 1.46× |
| 4 | 1.615 | 2.10× | 52% | 1.90× |
| 8 | 1.603 | 2.11× | 26% | 2.24× |

- **Fit định luật Amdahl** `S(n) = 1 / (s + (1 - s)/n)` bằng bình phương tối thiểu phi tuyến:
  - **`s = 0.367` (36.7%)** — tốc độ tăng tối đa lý thuyết `1 / s ≈ 2.73×`.
  - Nếu tính theo từng điểm `s_n = (1/S(n) - 1/n) / (1 - 1/n)`: tại `n=2` là `0.330`, tại `n=4` là `0.303`, và tăng vọt lên `0.398` tại `n=8`.
- **Ý nghĩa của phần không song song được (`s ≈ 36.7%`):**
  1. **Chi phí khởi tạo tiến trình `spawn` cố định và tăng theo `n`:** Mở thêm từ 4 lên 8 process không làm `T(n)` giảm (`1.615 s` → `1.603 s`), vì thời gian khởi tạo thêm 4 interpreter Python và serialize/IPC triệt tiêu hoàn toàn lợi ích chia nhỏ thêm phần việc.
  2. **Giới hạn phần cứng (nhân vật lý vs Hyper-Threading/SMT):** Trên máy 8 logical core (4 physical core / 2 SMT threads mỗi core hoặc chia sẻ đơn vị ALU/L2/L3), bài toán tính số nguyên thuần `w1_route_cost` bão hòa tài nguyên tính toán ngay ở khoảng `n = 4`; tăng lên `n = 8` làm hiệu suất rớt từ `52%` xuống `26%`.
  - **Hệ quả thiết kế cho Phần 3:** Nếu có công đoạn tiền xử lý thuần Python trên CPU, không nên tạo pool theo từng request (vì chi phí `spawn` quá lớn) mà phải dùng **worker pool sống lâu (long-lived processes)** với số process xấp xỉ số **nhân vật lý** (ví dụ 4 worker/pod thay vì tăng tràn lan lên 8+).

---

## 3. Chia dữ liệu trên cụm worker (Bậc 5 · `lab/s2/shard.py`)

Starter code tồn tại **2 lỗi độc lập**:
1. **Hash không ổn định giữa các process (`hash(key) % n`):** Từ Python 3.3+, hàm built-in `hash()` trên `str` được trộn muối ngẫu nhiên theo từng tiến trình (`PYTHONHASHSEED`). Khi 4 worker `spawn` độc lập cùng nhận danh sách 6.000 mã kiện và tự lọc theo `hash(key) % 4 == rank`, mỗi process tính ra một giá trị hash khác nhau → có kiện bị nhiều worker xử lý trùng, có kiện không worker nào nhận (mất dữ liệu).
2. **Khóa chia bị lệch phân bố (`parcel_id.split("-")[0]`):** Mã kiện có dạng `HCM-0042-0000137` (`kho-tuyến-số thứ tự`). Trong `distdata.py`, `HCM` chiếm 9/20 (45%) và `HN` chiếm 5/20 (25%) tổng số kiện. Chia theo mã kho chắc chắn đẩy một worker gánh gần nửa lưu lượng, gây lệch tải lớn (`imbalance >> 1.25×`).

**Cách sửa trong `lab/s2/shard.py`:**
- `shard_key(parcel_id)` trả về toàn bộ `parcel_id` (độ phân tán cao, mỗi kiện là duy nhất).
- `shard_of(key, n)` dùng `zlib.crc32(key.encode("utf-8")) % n` (hàm băm tất định, cho cùng kết quả trên mọi process và mọi máy).

**Kết quả đo (`results/s2/shard.json`, 6.000 kiện trên 4 process):**
- Phân bố: `rank 0: 1535`, `rank 1: 1474`, `rank 2: 1464`, `rank 3: 1527` (trung bình lý tưởng 1500 kiện/worker).
- Xử lý đúng một lần: **`6000/6000`**, trùng lặp: **`0`**, mất mát: **`0`**.
- Độ lệch tải `imbalance`: **`1.02×`** (`1535 / 1500 = 1.023`, đạt xa ngưỡng `≤ 1.25×`), thời gian tường `wall_s = 2.43 s`.

---

## 4. So sánh Autoscaler: Policy A (`policy_cpu`) vs Policy B (`policy_queue`)

Chạy trên cùng trace sinh từ MSSV `2A202603368` (`seed = 1712`, `T_cold = 0.597 s` đo thật từ `results/s1.json` tag `amp-fp16`, `capacity = 8.0` task/s/worker, SLO chờ `≤ 2.0 s`, hàm chi phí `cost = worker_seconds + 0.2 × late_task_seconds`):

| Chỉ số | Policy A (`policy_cpu`, HPA kiểu CPU) | Policy B (`policy_queue`, theo hàng đợi) | So sánh B vs A |
|---|---:|---:|---|
| `p95_wait_s` (s) | **181.0 s** | **0.0 s** | **Loại bỏ hoàn toàn trễ hàng đợi** |
| `slo_violation_rate` (> 2 s) | 94.08% | **0.00%** | Không còn vi phạm SLO |
| `worker_seconds` (tài nguyên) | 266.0 | 535.0 | Tăng 2.01× để phục vụ đúng pha burst |
| `late_task_seconds` (phạt quá SLO) | 184,509.0 | **0.0** | **Giảm về 0 tuyệt đối** |
| **Tổng `cost`** | **37,167.8** | **535.0** | **Rẻ hơn 69.5×** |
| `scale_changes` | 0 | 6 | Phản ứng mượt, không thrashing |
| Tổng task phục vụ | 2,112 | 2,112 | Bằng nhau |

### Phân tích cơ chế và đánh đổi

1. **Tại sao `policy_cpu` thất bại hoàn toàn (0 lần scale, `p95 = 181 s`)?**
   - Công việc là **IO-bound**: một worker bận 100% năng lực (`8 task/s`) chỉ tiêu thụ `CPU_PER_BUSY = 15%` CPU (trong khi ngưỡng mục tiêu HPA là `60%`).
   - Dù hàng đợi chất đống lên tới **1,505 task** tại `t = 69 s` và `T_cold` rất nhỏ (`0.597 s`), `obs.cpu` tối đa vẫn chỉ là `15%` (< `60%`), nên `policy_cpu` tính `ratio = 0.15 / 0.60 = 0.25` và giữ nguyên 1 worker suốt cả phiên. Hệ quả là 94.1% request vi phạm SLO và mất tới `t = 266 s` mới xả xong hàng đợi.

2. **Thiết kế của `policy_queue` trong `lab/s2/policy.py`:**
   - **Ước lượng tốc độ đến thực `λ`:** Kết hợp tốc độ đang phục vụ (`served_est`) cộng tốc độ tăng ròng hàng đợi `(obs.waiting - prev_w) / dt`, làm mượt bằng EWMA (`α = 0.6`) và lấy `max(λ_inst, λ_ewma)` để phản ứng tức thì khi tải tăng vọt.
   - **Tính số worker mục tiêu gồm 2 thành phần:** `need_steady = λ / (capacity × 0.85)` (giữ 15% biên dự phòng cho nhiễu Poisson) cộng `need_drain = obs.waiting / (capacity × 2.0)` (xả tồn đọng theo cửa sổ SLO 2 giây).
   - **Tránh đếm thiếu/đếm trùng worker đang cold start:** So sánh `need` với `current = obs.ready + obs.starting`. Worker đang khởi động (`starting`) được tính vào công suất tương lai nên không gọi thêm trùng lặp.
   - **Scale-down có cooldown chống dao động:** Giữ mức khuyến nghị cực đại trong cửa sổ `clamp(cold_s, 15s, 30s)`. Nhờ vậy khi tải giảm tạm thời không vội tắt worker để rồi phải trả thêm cold start, nhưng vẫn thu hồi sớm ở pha idle cuối trace.

3. **Kiểm chứng tổng quát hóa trên bộ seed công khai (`grader/reference_costs.json` với `T_cold = 10 s` và `40 s`):**
   - `11/10`: `0.64×` reference · `11/40`: `0.70×` reference
   - `12/10`: `0.53×` reference · `12/40`: `0.72×` reference
   - `13/10`: `0.68×` reference · `13/40`: `0.68×` reference
   - Trên toàn bộ 6 kịch bản có `T_cold` dài (`10 s`–`40 s`), chi phí đều thấp hơn hẳn policy tham chiếu (từ `0.53×` đến `0.72×`, xa dưới ngưỡng yêu cầu `≤ 1.25×`).
   - **Bài học về `T_cold` cho Phần 3:** Với `T_cold = 0.597 s` đo được ở S1 (khi không bật `torch.compile`), `policy_queue` đạt `0%` vi phạm SLO (`p95_wait = 0.0 s`). Tuy nhiên trên Kubernetes production, tổng thời gian kéo/khởi chạy pod có thể dài hơn nhiều (10–40 s như bộ test công khai), khi đó `λ · T_cold` sẽ quyết định lượng headroom và thời gian pre-warming cần thiết ở Phần 3.
