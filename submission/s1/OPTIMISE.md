# Phân tích tối ưu Pipeline GPU · Phần 1 (S1)

> **Khai báo trung thực về trạng thái S1 (theo `docs/setup.md` và `RULES.md`):**
> Máy cục bộ Windows 11 không có GPU NVIDIA/AMD ROCm (`results/env.json`: `torch: null`, `cuda_available: false`). Bài nộp **không bịa đặt số đo hay file `bench_*.json` giả**. Theo hướng dẫn dự phòng trong `docs/setup.md`, file `fixtures/s1_example.json` được sao chép nguyên trạng sang `results/s1.json` (giữ `"fixture": true`, `"valid": false`, `X_gpu_img_s = 2500.0`, `batch = 256`, `p50_ms = 95.0 ms`, `p95_ms = 110.0 ms`, `T_cold_s = 20.0 s`) để cung cấp đầu vào nhất quán cho S2 và S3, và chấp nhận điểm script S1 bằng 0/25 cho đến khi bổ sung các lượt đo thật trên Colab/Kaggle T4 GPU.

---

## 1. Chẩn đoán nút thắt trong `lab/s1/pipeline.py` (trước khi sửa)

Đọc trực tiếp mã nguồn baseline trong `lab/s1/pipeline.py` (87 dòng) và benchmark cố định `lab/s1/bench.py`, pipeline ResNet-18 trên 10.000 ảnh CIFAR-10 phóng lên `64×64` có **5 nút thắt được cài có chủ đích** trải dọc 3 pha *Data → Transfer → Compute*:

| # | Vị trí trong `lab/s1/pipeline.py` | Loại nút thắt | Hiện tượng quan sát trong code/profile | Tác động lên thời gian chạy |
|---|---|---|---|---|
| **B1** | `ParcelImages.__getitem__` (dòng 43–45) | **Data (CPU-bound)** | Mỗi mẫu ảnh `uint8 (32, 32, 3)` bị chuyển thành `PIL.Image`, resize bilinear trên CPU lên `64×64`, rồi `T.ToTensor()` (`float32`) và `T.Normalize()` tuần tự trên CPU. | `waiting for data` áp đảo `move+compute` trong `profile_baseline`; đồng thời dung lượng truyền qua PCIe tăng **16×** (`64×64×3×4 B = 48 KB` thay vì `32×32×3×1 B = 3 KB` cho `uint8` gốc). |
| **B2** | `NUM_WORKERS = 0`, thiếu `pin_memory` và `non_blocking` (dòng 30, 57–63, 70) | **Data + Transfer** | Main thread vừa load/resize ảnh vừa phát lệnh CUDA; bộ nhớ host là pageable memory nên `x.to(device)` buộc phải copy đồng bộ vào pinned staging buffer trước khi DMA. | CPU và GPU chạy nối tiếp thay vì gối đầu (pipeline overlap = 0); `nvidia-smi dmon` thấy `sm%` tụt thấp giữa các batch. |
| **B3** | `BATCH_SIZE = 16`, `INFER_BATCH = 16` (dòng 28–29) | **Compute (under-utilization)** | Batch 16 ảnh `64×64` chỉ chiếm vài trăm MB trên GPU 16 GB, tạo ra 625 bước/epoch với số phép tính mỗi kernel rất nhỏ. | GPU bị chi phối bởi overhead phát lệnh kernel (kernel launch bound) thay vì tính toán trên SM; throughput (`img/s`) cực thấp. |
| **B4** | `losses.append(loss.item())` trong `train_one_epoch` (dòng 75) + `opt.zero_grad()` (dòng 72) | **Transfer / Sync stall** | Gọi `.item()` ở **mỗi step** (625 lần/epoch) ép CPU dừng lại chờ toàn bộ CUDA stream hoàn tất (`cudaStreamSynchronize`) để đọc 1 số float về host. | Phá vỡ cơ chế thực thi bất đồng bộ của PyTorch; CPU không thể xếp trước batch kế tiếp vào hàng đợi GPU. |
| **B5** | `fp32` mặc định, layout `NCHW` chuẩn (dòng 48–49, 71, 82, 87) | **Compute** | Chạy toàn bộ Conv2d ở `fp32` trên GPU có Tensor Core (như T4 Turing `sm_75`) không khai thác được FP16 Tensor Core và băng thông VRAM `fp16` (nhỏ hơn 2×). | Bỏ lỡ tăng tốc 2×–3× ở pha compute sau khi đã tháo nút thắt dữ liệu. |

---

## 2. Lộ trình tối ưu từng yếu tố (1 thay đổi / 1 tag) và cơ sở kỹ thuật

Quy trình tối ưu theo nguyên tắc *"đo trước, sửa 1 thứ, giữ agreement ≥ 98% và loss tail ≤ 1.15× baseline"*:

### Tag 0 · `baseline` (trạng thái hiện tại của `lab/s1/pipeline.py`)
- **Cấu hình:** `BATCH_SIZE=16`, `INFER_BATCH=16`, `NUM_WORKERS=0`, resize + normalize bằng PIL trên CPU, `fp32`, `.item()` mỗi step.
- **Kỳ vọng trên profile:** `waiting for data` chiếm tỷ trọng lớn (~50–70% mỗi step) do PIL resize + `num_workers=0`, kết hợp `sm%` thấp vì batch 16 quá nhỏ.

### Tag 1 · `gpu-preproc` (chuyển resize/normalize lên GPU + truyền `uint8`)
- **Nút thắt nhắm tới:** B1 (Data + PCIe transfer).
- **Thay đổi duy nhất:** `ParcelImages.__getitem__` trả về trực tiếp tensor `uint8` kích thước `(3, 32, 32)` (hoặc `(32, 32, 3)`) không qua PIL; trong `train_one_epoch` và `infer_step`, sau khi tensor đã ở trên GPU, chuyển `float`, chuẩn hóa `(MEAN, STD)` và phóng lên `64×64` bằng `F.interpolate(..., size=(64, 64), mode="bilinear", align_corners=False, antialias=True)`.
- **Vì sao hiệu quả & kiểm soát tính đúng:**
  - Giảm **16×** băng thông PCIe (`uint8 32×32` vs `float32 64×64`) và giải phóng hoàn toàn CPU khỏi PIL resize.
  - Dùng `antialias=True` trong `F.interpolate` giúp khớp rất sát bộ lọc `PIL.Image.BILINEAR` trong `_reference_preds` của `bench.py` → bảo đảm `agreement ≥ 0.99` (vượt xa ngưỡng 0.98).

### Tag 2 · `batch-loader` (tăng `BATCH_SIZE`/`INFER_BATCH`, `pin_memory=True`, `non_blocking=True`, `num_workers=2`, bỏ `.item()` mỗi step)
- **Nút thắt nhắm tới:** B2, B3, B4 (GPU under-utilization + sync stall).
- **Thay đổi:**
  - Tăng `BATCH_SIZE = 128` (hoặc `64`, điều chỉnh `lr` tương ứng nếu cần để giữ `loss_tail_mean ≤ 1.15× baseline`), `INFER_BATCH = 256`.
  - Bật `pin_memory=True`, `num_workers=2`, `persistent_workers=True`, `x.to(device, non_blocking=True)`.
  - Tích lũy `loss.detach()` trên GPU, chỉ chuyển sang CPU `.tolist()` một lần sau vòng lặp epoch; dùng `opt.zero_grad(set_to_none=True)`.
- **Vì sao hiệu quả:** Bão hòa các SM của GPU, giảm số lần phát kernel 8×–16×, loại bỏ 625 điểm đồng bộ CPU–GPU cưỡng bức.

### Tag 3 · `amp-fp16` (Mixed Precision FP16 + `channels_last` + `cudnn.benchmark`)
- **Nút thắt nhắm tới:** B5 (Compute-bound sau khi dữ liệu đã đủ nhanh).
- **Thay đổi:**
  - Train: `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")`, `torch.backends.cudnn.benchmark = True`, `model.to(memory_format=torch.channels_last)`.
  - Inference: `model.to(device=device, memory_format=torch.channels_last).half().eval()` và `x.half().to(memory_format=torch.channels_last)` trong `infer_step`.
- **Vì sao hiệu quả:** Kích hoạt FP16 Tensor Cores của Tesla T4 (`sm_75`) và nhân đôi băng thông bộ nhớ hiệu dụng; `channels_last` (NHWC) giúp cuDNN chọn trực tiếp kernel Tensor Core mà không cần transpose nội bộ.

---

## 3. Phân tích các thay đổi KHÔNG giúp ích (hoặc phản tác dụng)

Theo yêu cầu rubric S1, cần chỉ rõ ít nhất một tối ưu "tưởng là tốt" nhưng thực tế không giúp ích hoặc làm tệ hơn:

1. **Tăng `NUM_WORKERS = 8` trên máy ít lõi CPU (ví dụ Colab T4 chỉ có 2 vCPU):**
   - **Hiện tượng:** Throughput không tăng mà thường **giảm** (cả train lẫn infer) và thời gian khởi tạo `DataLoader` tăng thêm vài giây.
   - **Nguyên nhân:** 8 worker process tranh giành 2 vCPU gây oversubscription và context-switching liên tục; đồng thời 8 worker tiêu tốn gấp 4× bộ nhớ RAM host và overhead IPC qua queue. Khi tiền xử lý đã được chuyển lên GPU (chỉ đọc mảng `uint8` 32×32 từ RAM), chỉ cần `num_workers = 2` (tối đa bằng số vCPU) là đã đủ bão hòa GPU.

2. **Dùng `bfloat16` thay vì `float16` trên Tesla T4 (`sm_75`):**
   - **Hiện tượng:** Tốc độ không nhanh hơn `fp32` (thậm chí chậm hơn) dù giảm nửa kích thước tensor.
   - **Nguyên nhân:** Kiến trúc Turing (`sm_75`) **không có phần cứng Tensor Core cho `bf16`** (chỉ có từ Ampere `sm_80` trở lên). PyTorch phải mô phỏng hoặc ép kiểu qua `fp32`, mất hoàn toàn lợi ích phần cứng.

3. **Dùng `torch.compile(model)` cho dịch vụ phải scale-out nhanh:**
   - **Hiện tượng:** Pass 2 (steady-state `infer img/s`) có thể tăng thêm ~10–25%, nhưng cột **`cold_start_s`** (Pass 1 = load weights + compile + batch đầu) tăng vọt từ ~1–3 s lên **20–45 s**.
   - **Nguyên nhân & hệ quả cho S2/S3:** Quá trình tracing TorchDynamo + sinh kernel Triton (Inductor) chạy ở lần gọi đầu tiên. Như mô phỏng S2 đã chứng minh, `T_cold = 20 s` khiến p95 wait trong burst lên tới `8.0 s` ngay cả với `policy_queue`, và ở S3 mỗi giây cold start tăng thêm đòi hỏi thêm `λ · ΔT_cold` request headroom trong hàng đợi.

---

## 4. Trả lời các câu hỏi tự kiểm S1

1. **Nếu chỉ được sửa một thứ duy nhất, chọn thứ gì?**
   - Chuyển tiền xử lý (resize + normalize) sang GPU kết hợp tăng `BATCH_SIZE`/`INFER_BATCH` (hoặc nếu chỉ đúng 1 biến: tách PIL resize khỏi vòng lặp CPU bằng GPU `F.interpolate` với `uint8`), vì theo định luật Amdahl nếu CPU chỉ cấp kịp vài trăm ảnh/giây thì mọi tối ưu compute trên GPU (FP16, Tensor Core, `torch.compile`) đều bị CPU chặn đầu.
2. **Throughput tăng thì p95 latency tăng hay giảm? Chọn batch nào cho SLO 200 ms?**
   - Khi tăng `INFER_BATCH`, **throughput (`img/s`) tăng** nhưng **độ trễ theo batch (`p95_ms`) cũng tăng theo** (như chính số fixture thể hiện: `batch = 256` đạt `2,500 img/s` nhưng `p95_ms = 110 ms` chỉ riêng bước compute). Nếu dịch vụ có SLO end-to-end `200 ms` (bao gồm mạng + hàng đợi + tiền xử lý + suy luận), không thể tăng batch vô hạn (ví dụ `batch = 512` sẽ đẩy compute lên ~200 ms, chắc chắn vỡ SLO); cần chọn batch trung gian (ví dụ `batch = 64–128` hoặc dùng dynamic batching với `max_batch_delay ≤ 20 ms`, giữ compute p95 dưới ~60–110 ms).
3. **Cold start gồm những phần nào?**
   - Trong `bench.py`: `T_cold_s` gồm tải trọng số vào VRAM + khởi tạo model (`prepare_for_inference`) + CUDA context & cuDNN autotune (`benchmark=True`) + biên dịch JIT (`torch.compile` nếu bật) + suy luận batch đầu tiên. Trong thực tế production (S3), còn cộng thêm kéo/khởi động container image và readiness probe, nên tổng `T_cold` thường ở mức **15–30 s** (khớp với `T_cold_s = 20.0 s` của fixture dùng trong S2 và S3).
