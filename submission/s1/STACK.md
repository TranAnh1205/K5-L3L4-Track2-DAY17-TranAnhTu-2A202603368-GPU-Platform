# Phân tích Stack GPU · Phần 1 (S1)

> **Bằng chứng môi trường thực tế (`results/env.json`):** Đo trực tiếp trên **Google Colab · NVIDIA Tesla T4 GPU** (Linux `6.6.159+`, `x86_64`, `2 vCPU`, `15360 MiB VRAM`, `cuda_available: true`).

---

## 1. Chuỗi từ phần cứng đến framework của máy đo S1

### 1.1. Thông số thực tế từ `python run.py check env` (`results/env.json`) và `nvidia-smi`

| Tầng | Giá trị đo thực tế trên Colab T4 (`results/env.json`) | Vai trò trong pipeline S1 |
|---|---|---|
| **Phần cứng (Hardware)** | **NVIDIA Tesla T4** (kiến trúc Turing, **Compute Capability `7.5` (`sm_75`)**, 15,360 MiB GDDR6, có FP16 Tensor Cores), Host CPU `x86_64` (**2 vCPU**) | Thực thi kernel CUDA (Conv2d, BatchNorm, MatMul) và cấp dữ liệu từ host qua PCIe |
| **Hệ điều hành (OS)** | `Linux 6.6.159+` (`x86_64`) | Quản lý tiến trình, bộ nhớ pinned host và giao tiếp thiết bị PCIe |
| **GPU Kernel Driver & CUDA Driver API** | **NVIDIA Driver `580.82.07`** (hỗ trợ CUDA Driver API đến `13.0`, `libcuda.so`) | Trung gian giữa OS/user-space và phần cứng GPU, lập lịch CUDA stream và quản lý VRAM |
| **CUDA Runtime (`libcudart`)** | **`13.0`** (`torch_cuda: "13.0"`, đóng gói cùng wheel PyTorch) | Cung cấp API cấp phát bộ nhớ, copy H2D/D2H (`non_blocking`) và phóng kernel |
| **Thư viện toán học GPU** | **cuDNN `92800`** (cuDNN 9.2.8), cuBLAS | Tối ưu các toán tử Conv2d/BatchNorm/Pooling (chọn kernel Tensor Core FP16 khi bật `channels_last` + `cudnn.benchmark`) |
| **Ngôn ngữ & Framework** | **Python `3.13.16`**, **PyTorch `2.14.1+cu130`**, `torchvision` | Autograd, `DataLoader`, `torch.amp.autocast("cuda", float16)`, `GradScaler` |
| **Ứng dụng** | `lab/s1/pipeline.py` (ResNet-18 train 1 epoch & batched inference trên 10k ảnh 64×64) | Pipeline nghiệp vụ phân loại ảnh kiện hàng LogiX-VN |

### 1.2. Sơ đồ chuỗi Stack

```mermaid
flowchart TB
  App["Ứng dụng: lab/s1/pipeline.py (ResNet-18, uint8 GPU preproc, FP16 AMP)"]
  FW["Framework: PyTorch 2.14.1+cu130 + torchvision (Python 3.13.16)"]
  Libs["Thư viện GPU: cuDNN 92800 (Conv2d/BN), cuBLAS (GEMM)"]
  RT["CUDA Runtime API: CUDA 13.0 (libcudart đóng gói trong wheel PyTorch)"]
  DRV["CUDA Driver API (libcuda) + NVIDIA Kernel Driver 580.82.07 (Linux 6.6.159+)"]
  HW["Phần cứng: NVIDIA Tesla T4 (Turing sm_75, 15,360 MiB VRAM, FP16 Tensor Cores)"]

  App --> FW --> Libs --> RT --> DRV --> HW
```

- **Lưu ý ranh giới driver vs runtime:** Wheel `torch==2.14.1+cu130` mang theo **CUDA Runtime `13.0`** và **cuDNN `92800`** ở user-space, còn **NVIDIA Driver `580.82.07`** do host quản lý. Vì driver `580.82.07` hỗ trợ tới CUDA `13.0` (≥ `torch_cuda = 13.0`), chuỗi stack tương thích hoàn toàn và `torch.cuda.is_available() == True`.

---

## 2. Trả lời hai câu hỏi kiến trúc

### Câu hỏi 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi sẽ gặp:**
  - PyTorch sẽ ném lỗi `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` hoặc `RuntimeError: CUDA error: CUDA driver version is insufficient for CUDA runtime version` (mã lỗi CUDA `35` — `cudaErrorInsufficientDriver`).
  - Khi kiểm tra `torch.cuda.is_available()`, kết quả có thể trả về `False` kèm cảnh báo `UserWarning: CUDA initialization: The NVIDIA driver on your system is too old...`.
- **Tầng xảy ra lỗi:**
  - Nằm tại **ranh giới giữa tầng CUDA Runtime (`libcudart` đi kèm wheel PyTorch) và tầng CUDA Driver (`libcuda` / kernel driver trên OS)**.
  - **Lý do kỹ thuật:** CUDA đảm bảo **tương thích ngược (backward compatibility)** — tức driver `580.82.07` (hỗ trợ CUDA `13.0`) chạy tốt các wheel build cho CUDA `12.4` hoặc `12.8`. Ngược lại, CUDA **không** tự động tương thích xuôi: nếu host chỉ cài driver cũ (ví dụ chỉ hỗ trợ CUDA `12.2`) mà cài wheel `torch+cu130`, lệnh khởi tạo CUDA context sẽ bị từ chối ngay ở tầng giao tiếp Runtime → Driver (trừ khi quản trị viên cài riêng gói *CUDA Forward Compatibility* trên Data Center GPU được hỗ trợ).

### Câu hỏi 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`Tesla T4 · sm_75`) sẽ ra sao?

- **Hiện tượng trên máy đo (`Tesla T4`, `capability: [7, 5]` → `sm_75`):**
  - Image/wheel chỉ biên dịch cho **`sm_90`** (kiến trúc NVIDIA Hopper, ví dụ H100, Compute Capability `9.0`) sẽ **không chạy được kernel trên Tesla T4 (`sm_75`)**.
  - Khi khởi tạo hoặc gọi kernel CUDA đầu tiên, PyTorch phát cảnh báo không tương thích kiến trúc (`Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation. The current PyTorch install supports CUDA capabilities sm_90`) và báo lỗi **`RuntimeError: CUDA error: no kernel image is available for execution on the device`** (`cudaErrorNoKernelImageForDevice`).
- **Lý do kỹ thuật (SASS vs PTX):**
  - `sm_90` là mã máy **SASS** biên dịch riêng cho tập lệnh phần cứng của Hopper (chứa các lệnh như WGMMA, TMA, FP8 Tensor Core không hề tồn tại trên phần cứng Turing `sm_75`). Mã SASS không tương thích ngược xuống GPU đời cũ hơn.
  - Ngay cả khi image có kèm mã trung gian **PTX (`compute_90`)**, trình biên dịch JIT trong NVIDIA Driver chỉ biên dịch PTX lên kiến trúc **bằng hoặc mới hơn** (`compute_75` → chạy được trên `sm_75`, `sm_80`, `sm_89`, `sm_90`), **không thể** hạ ngược `compute_90` xuống chạy trên `sm_75`.
  - **Cách khắc phục:** Sử dụng image/wheel được biên dịch đa kiến trúc có bao gồm `7.5` (`TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"`).
