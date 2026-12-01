# Phân tích Stack GPU · Phần 1 (S1)

> **Khai báo nguồn S1 (theo `docs/setup.md`):** Máy cục bộ chạy Windows 11 không có GPU NVIDIA/AMD ROCm và chưa cài PyTorch (`results/env.json`: `torch: null`, `cuda_available: false`). Do chưa chạy được trên GPU thật trong phiên hiện tại, bài sử dụng nguyên bản file dự phòng `fixtures/s1_example.json` sao chép sang `results/s1.json` (giữ nguyên `"fixture": true`, `"valid": false`, `gpu: "Tesla T4 (placeholder)"`, `X_gpu_img_s: 2500.0`, `T_cold_s: 20.0`). Mục tiêu của tài liệu này là trình bày đầy đủ chuỗi stack phần cứng–phần mềm (đối chiếu giữa máy cục bộ và cấu hình GPU tham chiếu Tesla T4 trên Colab) và trả lời chính xác hai câu hỏi kiến trúc của S1.

---

## 1. Chuỗi từ phần cứng đến framework

### 1.1. Trạng thái thực tế ghi nhận bởi `python run.py check env` (`results/env.json`)

| Tầng | Giá trị trên máy cục bộ (`results/env.json`) | Giá trị tham chiếu trên GPU Colab (Tesla T4) |
|---|---|---|
| **Phần cứng (Hardware)** | CPU AMD64 (8 logical cores), không có NVIDIA/ROCm GPU | NVIDIA Tesla T4 (kiến trúc Turing, **Compute Capability `sm_75`**, 16 GB GDDR6, có FP16 Tensor Cores) |
| **Hệ điều hành (OS)** | Windows 11 (`AMD64`) | Linux x86_64 (Ubuntu container trên Colab) |
| **GPU Kernel Driver (`nvidia.ko` / `libcuda`)** | Không có (`nvidia-smi` không tồn tại) | NVIDIA Driver (ví dụ 535.x / 550.x) hỗ trợ CUDA Driver API đến 12.2 / 12.4 |
| **CUDA Runtime (`libcudart`)** | `null` | `torch_cuda` (ví dụ `12.1` hoặc `12.4`) đóng gói sẵn trong wheel PyTorch |
| **Thư viện toán học GPU** | `null` | cuDNN (ví dụ `90100`), cuBLAS, cuBLASLt |
| **Ngôn ngữ & Framework** | Python `3.13.8`, `torch: null` | Python `3.10–3.12`, PyTorch `2.x` + `torchvision` |
| **Ứng dụng** | `lab/s1/pipeline.py` (chỉ chạy kiểm tra S2/S3 trên laptop) | `lab/s1/pipeline.py` (ResNet-18 train 1 epoch & batched inference) |

### 1.2. Sơ đồ chuỗi Stack (từ ứng dụng xuống phần cứng)

```mermaid
flowchart TB
  App["Ứng dụng: lab/s1/pipeline.py (ResNet-18, DataLoader, autocast)"]
  FW["Framework: PyTorch + torchvision (ATen dispatcher, Autograd, CUDA allocator)"]
  Libs["Thư viện GPU: cuDNN (Conv2d/BatchNorm), cuBLAS (GEMM), NCCL"]
  RT["CUDA Runtime API (libcudart) — đóng gói trong wheel PyTorch"]
  DRV["CUDA Driver API (libcuda.so) + Kernel Driver (nvidia.ko / WDDM)"]
  HW["Phần cứng GPU: NVIDIA Tesla T4 (Turing sm_75, 40 SMs, 320 Tensor Cores, 16 GB VRAM)"]

  App --> FW --> Libs --> RT --> DRV --> HW
```

- **Ranh giới quan trọng:** PyTorch wheel đi kèm **CUDA Runtime (`libcudart`)** và **cuDNN/cuBLAS** ở user-space, nhưng **không** đi kèm **NVIDIA Driver (`libcuda` + kernel driver)** — driver luôn do hệ điều hành/host quản lý. Vì vậy container/venv có thể dùng nhiều phiên bản PyTorch CUDA khác nhau miễn là **driver của host đủ mới** để đáp ứng CUDA Runtime bên trong wheel.

---

## 2. Trả lời hai câu hỏi kiến trúc

### Câu hỏi 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi sẽ gặp:**
  - Ở mức PyTorch: `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` hoặc `RuntimeError: CUDA error: CUDA driver version is insufficient for CUDA runtime version` (mã lỗi CUDA `35` — `cudaErrorInsufficientDriver`).
  - Trong một số trường hợp `torch.cuda.is_available()` có thể trả về `False` kèm `UserWarning: CUDA initialization: The NVIDIA driver on your system is too old...`.
- **Tầng xảy ra lỗi:**
  - Nằm tại **ranh giới giữa tầng CUDA Runtime (`libcudart` đi kèm wheel PyTorch) và tầng CUDA Driver (`libcuda` / kernel driver trên OS)**.
  - **Lý do kỹ thuật:** Hệ sinh thái CUDA đảm bảo **tương thích ngược (backward compatibility)** — tức driver hỗ trợ tối đa CUDA `12.4` vẫn chạy tốt wheel PyTorch build với CUDA Runtime `11.8` hoặc `12.1`. Ngược lại, CUDA **không** đảm bảo tương thích xuôi mặc định: nếu driver chỉ hỗ trợ tối đa CUDA `11.8` mà cài wheel build cho CUDA `12.4`, lệnh khởi tạo CUDA context sẽ gọi API driver phiên bản mới hơn mức `libcuda` hiện có và bị từ chối ngay khi khởi tạo (trừ khi quản trị viên cài riêng gói *CUDA Forward Compatibility* trên các dòng Data Center GPU được hỗ trợ).

### Câu hỏi 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- **Bối cảnh thiết bị:**
  - Nếu chạy trên **GPU tham chiếu Tesla T4 (Turing, Compute Capability `sm_75`)**: image/binary chỉ chứa mã máy SASS cho `sm_90` (NVIDIA Hopper, ví dụ H100, Compute Capability 9.0) sẽ **không chạy được kernel trên GPU**. Khi PyTorch gọi kernel CUDA đầu tiên, chương trình sẽ báo lỗi:
    - `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`), thường kèm cảnh báo lúc khởi tạo: `Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation. The current PyTorch install supports CUDA capabilities sm_90.`
  - Nếu chạy trên **laptop cục bộ hiện tại** (`results/env.json`, không có GPU NVIDIA và không có driver): thậm chí không vượt qua bước khởi tạo CUDA (`torch.cuda.is_available() == False`), nên không tạo được CUDA context trước khi đến bước kiểm tra kiến trúc `sm_XX`.
- **Lý do kỹ thuật (SASS vs PTX):**
  - `sm_90` là **SASS (native machine code)** được biên dịch đặc thù cho tập lệnh phần cứng của kiến trúc Hopper (ví dụ các lệnh WGMMA, TMA, FP8 Tensor Core không hề tồn tại trên Turing `sm_75`). Mã SASS không tương thích ngược xuống kiến trúc cũ hơn.
  - Ngay cả khi image có nhúng mã trung gian **PTX (`compute_90`)**, trình biên dịch JIT trong NVIDIA Driver chỉ có thể biên dịch PTX lên kiến trúc **bằng hoặc mới hơn** (`compute_75` → chạy được trên `sm_75`, `sm_80`, `sm_89`, `sm_90`), **không thể** hạ ngược `compute_90` xuống chạy trên `sm_75`.
  - **Cách khắc phục đúng:** Build hoặc chọn wheel/container hỗ trợ đa kiến trúc (`TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"`), bảo đảm có `sm_75` (hoặc `compute_75`) cho Tesla T4.
