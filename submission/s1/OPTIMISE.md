# Phân tích tối ưu Pipeline GPU · Phần 1 (S1)

- **Thiết bị đo thật:** NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM), 2 vCPU, Linux `6.6.159+`, NVIDIA Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, cuDNN `92800` ([results/env.json](../../results/env.json)).
- **Bằng chứng đo đạc:** [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), các file raw benchmark `results/s1/bench_*.json`, mã nguồn cuối [lab/s1/pipeline.py](../../lab/s1/pipeline.py) và file xuất [results/s1.json](../../results/s1.json) (`valid: true`, nguồn `bench_amp-fp16.json`).

---

## 1. Đo Baseline và Profile trước khi sửa

Kết quả đo `baseline` (`BATCH_SIZE = 16`, `INFER_BATCH = 16`, `NUM_WORKERS = 0`, PIL resize + normalize trên CPU, `fp32`, `.item()` mỗi step):

- **Profile (`results/s1/profile_baseline_summary.json`):**
  - `waiting for data (median)`: **`5.98 ms / step`** (**26.1%** thời gian mỗi step)
  - `move + compute (median)`: **`16.95 ms / step`** (**73.9%** thời gian mỗi step)
- **Benchmark (`results/s1/bench_baseline.json`):**
  - **Train:** `776.8 img/s` (`12.87 s / epoch`, `loss_tail_mean = 1.8920`)
  - **Infer:** `1,853.0 img/s` (`batch = 16`, `p50 = 3.32 ms`, `p95 = 3.64 ms`, `cold_start = 0.194 s`, `agreement = 1.0000`)

**Chẩn đoán nút thắt từ profile & code `lab/s1/pipeline.py`:**
1. **`waiting for data = 5.98 ms` cho mỗi batch chỉ 16 ảnh** là do `ParcelImages.__getitem__` dùng PIL phóng ảnh `32×32 → 64×64` và chuyển `float32` tuần tự trên main thread (`NUM_WORKERS = 0`, không `pin_memory`), đồng thời đẩy lượng dữ liệu qua PCIe lớn gấp **16×** (`float32 64×64` vs `uint8 32×32`).
2. **`move + compute = 16.95 ms` cho batch 16** quá cao trên T4 (GPU 15 GB đang bị đói việc): batch 16 gây **kernel-launch overhead** chiếm phần lớn thời gian; vòng lặp `train_one_epoch` gọi `loss.item()` **625 lần/epoch** ép CPU dừng đồng bộ với CUDA stream ở mọi bước; và toàn bộ Conv2d chạy ở `fp32` bỏ phí hoàn toàn **FP16 Tensor Cores** của kiến trúc Turing (`sm_75`).

---

## 2. Tổng hợp kết quả qua từng lượt thay đổi (1 tag / 1 thay đổi)

| Tag | Thay đổi chính | Train `img/s` | Train speed-up | `loss_tail` | Infer `img/s` | Infer speed-up | `p50 / p95` (ms) | `cold` (s) | Agreement | Hợp lệ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | Code gốc (`bs=16`, `workers=0`, PIL CPU, `fp32`) | 776.8 | 1.00× | 1.8920 | 1,853.0 | 1.00× | 3.32 / 3.64 | 0.194 | 1.0000 | ✓ |
| `workers8` | **Chỉ tăng `NUM_WORKERS = 8`** *(không giúp ích)* | 775.8 | **1.00×** | 1.8857 | **1,507.2** | **0.81×** | 5.02 / 9.47 | 0.446 | 1.0000 | ✓ *(chậm hơn)* |
| `gpu-preproc` | Đưa resize + normalize lên GPU (`uint8` H2D, `workers=2`, `pin_memory`) | 789.3 | 1.02× | 1.8669 | 2,567.3 | **1.39×** | 5.13 / 5.57 | 0.227 | 0.9955 | ✓ |
| `batch-loader` | `BATCH_SIZE=128`, `INFER_BATCH=256`, `persistent_workers`, bỏ `.item()`, `AdamW` | 2,042.7 | **2.63×** | **1.4202** | 9,322.7 | **5.03×** | 24.31 / 25.52 | 0.258 | 0.9950 | ✓ |
| **`amp-fp16`** *(exported)* | **FP16 AMP + `GradScaler` + `channels_last` + `cudnn.benchmark`** | **2,136.6** | **2.75×** | **1.4618** | **19,539.8** | **10.54×** | **6.69 / 11.49** | **0.597** | **0.9950** | **✓ (Tốt nhất)** |

> Mọi lượt tối ưu đều vượt xa ngưỡng kiểm định: `agreement ≥ 0.995` (ngưỡng `≥ 0.98`), `loss_tail_mean ≤ 1.46` (tốt hơn hẳn baseline `1.8920`, xa dưới ngưỡng phạt `1.15 × 1.892 = 2.176`), `infer speed-up = 10.54×` (ngưỡng T4 `3.0×`), `train speed-up = 2.75×` (ngưỡng T4 `1.8×`).

---

## 3. Phân tích chi tiết từng tag (*Nút thắt → Thay đổi → Trước/Sau → Vì sao*)

### Tag 1 · `workers8` — **Thay đổi KHÔNG giúp ích (làm chậm inference 19%)**
- **Nút thắt nhắm tới:** Giả thuyết ban đầu là `waiting for data = 5.98 ms` sẽ giảm nếu mở thật nhiều DataLoader worker (`NUM_WORKERS = 8`).
- **Thay đổi:** Chỉ sửa duy nhất `NUM_WORKERS = 0 → 8` trong `lab/s1/pipeline.py`.
- **Số trước / sau:**
  - Train: `776.8 → 775.8 img/s` (`1.00×`, không nhanh hơn chút nào).
  - Infer: **`1,853.0 → 1,507.2 img/s` (`0.81×` — chậm đi 19%)**, `p95` xấu đi hơn 2.6× (`3.64 → 9.47 ms`), `cold_start` tăng hơn 2× (`0.194 → 0.446 s`).
- **Vì sao phản tác dụng?**
  - `results/env.json` ghi nhận máy Colab T4 chỉ có **`cpu_count: 2` (2 vCPU)**.
  - Tạo 8 worker process trên 2 vCPU gây **CPU oversubscription** và context-switching liên tục; 8 worker tranh nhau 2 lõi CPU cùng chi phí fork/spawn và truyền tensor `float32 64×64` qua IPC queue làm nghẽn cả host lẫn bước đọc batch ở inference.
  - Bài học rút ra: Không tăng `num_workers` vượt quá số vCPU thực tế (`num_workers = 2` là đủ) và phải giảm lượng việc CPU bằng cách đẩy tiền xử lý lên GPU.

### Tag 2 · `gpu-preproc` — Tháo nút thắt dữ liệu CPU & băng thông PCIe
- **Nút thắt thấy ở baseline:** CPU phải gọi PIL resize từng ảnh `32×32 → 64×64`, chuyển `float32` và đẩy lượng byte lớn gấp 16× qua PCIe.
- **Thay đổi:** `ParcelImages.__getitem__` trả trực tiếp tensor `uint8 (32, 32, 3)`; bật `num_workers = 2`, `pin_memory = True`, `non_blocking = True`; chuyển `permute + float/255 + F.interpolate(..., size=(64, 64), mode="bilinear", align_corners=False, antialias=True) + normalize` vào hàm `_prep_gpu()` chạy ngay trên CUDA.
- **Số trước / sau:**
  - Infer: **`1,853.0 → 2,567.3 img/s` (`1.39×`)**, `agreement = 0.9955` (nhờ `antialias=True` khớp sát `PIL.Image.BILINEAR`).
  - Train: `776.8 → 789.3 img/s` (`1.02×`).
- **Vì sao train gần như chưa tăng ở bước này?**
  - Vì theo profile baseline, `compute + sync` chiếm tới `73.9%` (`16.95 ms`) do `BATCH_SIZE = 16` quá nhỏ và `loss.item()` chặn đồng bộ 625 lần/epoch. Tháo nút thắt data giúp inference tăng ngay `1.39×` và **mở đường** cho các tối ưu batch & compute ở hai bước kế tiếp.

### Tag 3 · `batch-loader` — Bão hòa GPU SM & loại bỏ điểm đồng bộ CPU–GPU
- **Nút thắt thấy ở `gpu-preproc`:** GPU vẫn bị giới hạn bởi kernel-launch overhead ở batch 16 và 625 lần đồng bộ `loss.item()` trong `train_one_epoch`.
- **Thay đổi:** Tăng `BATCH_SIZE = 128`, `INFER_BATCH = 256`, bật `persistent_workers = True`, tích lũy `loss.detach()` trên GPU và chỉ `.cpu().tolist()` một lần cuối epoch, dùng `opt.zero_grad(set_to_none=True)` và `AdamW(lr=1e-3)` để bảo đảm hội tụ tốt dù số bước/epoch giảm 8×.
- **Số trước / sau:**
  - Train: **`789.3 → 2,042.7 img/s` (`2.63×` vs baseline)**, `epoch_s` giảm từ `12.87 s` xuống `4.90 s`, `loss_tail_mean` giảm mạnh từ `1.8920` xuống **`1.4202`**.
  - Infer: **`2,567.3 → 9,322.7 img/s` (`5.03×` vs baseline)**, nhưng `p95` mỗi batch tăng từ `5.57 ms` (`batch=16`) lên **`25.52 ms`** (`batch=256`).
- **Vì sao hiệu quả:** Giảm 8×–16× số lần phát kernel, loại bỏ toàn bộ điểm chặn `.item()` và đưa đủ khối lượng tính song song lên 40 SM của Tesla T4.

### Tag 4 · `amp-fp16` (tag được export sang `results/s1.json`) — Khai thác FP16 Tensor Cores của Turing `sm_75`
- **Nút thắt thấy ở `batch-loader`:** Sau khi dữ liệu và kích thước batch đã đủ bão hòa GPU, toàn bộ 40 SM vẫn chạy toán tử Conv2d ở `fp32` (không dùng 320 FP16 Tensor Cores của T4) và layout `NCHW` chuẩn.
- **Thay đổi:** Bật `torch.backends.cudnn.benchmark = True`, chuyển model và tensor sang `memory_format=torch.channels_last`; train dùng `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")`; inference dùng `model.half()` + input `float16`.
- **Số trước / sau:**
  - Train: **`2,042.7 → 2,136.6 img/s` (`2.75×` vs baseline)**, `epoch_s = 4.68 s`, `loss_tail_mean = 1.4618`.
  - Infer: **`9,322.7 → 19,539.8 img/s` (`10.54×` vs baseline)** — tăng hơn gấp đôi so với `batch-loader`! Đặc biệt **`p95` giảm hơn một nửa từ `25.52 ms` xuống chỉ `11.49 ms`** (`p50 = 6.69 ms`), `cold_start = 0.597 s`, `agreement = 0.9950`.
- **Vì sao hiệu quả:** FP16 giảm nửa băng thông VRAM và kích hoạt trực tiếp Tensor Core trên `sm_75`; `channels_last` (NHWC) giúp cuDNN 9.2.8 dùng thẳng thuật toán Tensor Core không cần transpose; `cudnn.benchmark=True` tự chọn kernel tối ưu ở batch đầu (làm `cold_start` tăng nhẹ từ `0.258 s` lên `0.597 s`, đánh đổi rất xứng đáng cho mức tăng tốc `2.1×` ở steady-state).

---

## 4. Trả lời các câu hỏi tự kiểm S1

1. **Nếu chỉ được sửa một thứ duy nhất, chọn thứ gì?**
   - Chọn tăng **`BATCH_SIZE`/`INFER_BATCH` + bỏ sync `.item()`** (sau khi thấy profile baseline có `compute+sync = 16.95 ms` chiếm `73.9%` mỗi step), vì đó là nút thắt lớn nhất tạo bước nhảy vọt từ `1.39×` lên `5.03×` (infer) và từ `1.02×` lên `2.63×` (train).
2. **Throughput tăng thì p95 latency tăng hay giảm? Chọn batch nào cho SLO 200 ms?**
   - Khi tăng batch trong cùng độ chính xác (`fp32`: `batch=16 → 256`), throughput tăng `3.6×` (`2,567 → 9,323 img/s`) nhưng **`p95` tăng theo từ `5.57 ms` lên `25.52 ms`**. Ngược lại, khi tăng tốc độ tính trên mỗi batch bằng phần cứng (chuyển sang `fp16` Tensor Core + `channels_last` ở `amp-fp16`), **cả throughput đều tăng (`9,323 → 19,540 img/s`) VÀ `p95` giảm mạnh (`25.52 → 11.49 ms`)**.
   - Với dịch vụ SLO `200 ms` ở Phần 3, `batch = 256` ở `amp-fp16` chỉ mất `11.49 ms` compute — hoàn toàn dư dả dưới SLO `200 ms` (chừa đủ biên cho mạng, hàng đợi dynamic batching `≤ 15 ms` và định tuyến).
3. **Cold start của bạn là bao nhiêu giây, gồm những phần nào?**
   - Trong benchmark `bench_amp-fp16.json`, `T_cold_s = 0.597 s` (gồm nạp state dict ResNet-18 vào VRAM, chuyển `.half()` + `channels_last`, chạy cuDNN autotune của `cudnn.benchmark=True` ở batch đầu tiên). Lưu ý: trên Kubernetes production (S3), tổng pod startup còn cộng thêm thời gian khởi chạy container và nạp runtime/weights từ ổ đĩa (~10–20 s nếu chưa có local image cache), nhưng chỉ riêng phần khởi tạo model + warmup GPU đo được thực tế là **`0.597 s`** (`~0.6 s`).
