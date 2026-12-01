# Thiết kế Scale 100× · LogiX-VN ParcelSort AI

> **Bằng chứng đo đạc trực tiếp đầu vào:**
> - **Từ S1 ([results/s1.json](../../results/s1.json) — đo thật trên NVIDIA Tesla T4, `valid: true`, tag `amp-fp16`):** `X_gpu_img_s = 19,539.75 img/s` (tăng tốc **`10.54×`** so với baseline `1,853 img/s`), `batch = 256`, `p50 = 6.69 ms`, **`p95 = 11.49 ms`**, **`T_cold = 0.597 s`**, `agreement = 99.50%`.
> - **Từ S2 ([results/s2.json](../../results/s2.json) — đo thật trên laptop cục bộ):** Ma trận song song (`w3/async = 7.52×`, `w3/threads = 7.95×`, `w1/processes` fit Amdahl `s = 0.367` bão hòa ở `n = 4`), shard `crc32(parcel_id) % n` đạt `imbalance = 1.02×` (0 mất/trùng), và autoscaler `policy_queue` trên seed `1712` (`T_cold = 0.597 s`) giảm `p95_wait` từ **`181.0 s`** (`policy_cpu`) xuống **`0.0 s`** (chi phí giảm **`69.5×`**, từ `37,167.8` xuống `535.0`).
> - Mọi con số dưới đây khớp 100% với [design.yaml](design.yaml) và 3 manifest trong `submission/s3/manifests/`.

---

## 1. Ứng dụng và tải

- **Người dùng & bài toán:** Hệ thống **LogiX-VN ParcelSort AI** phục vụ vận hành tự động tại **100 trung tâm khai thác** trên toàn quốc (mở rộng **100×** so với bản pilot 1 kho × 10 băng chuyền × 3 góc camera × 10 kiện/s = `300 frames/s`). Tổng cộng **3,000 camera công nghiệp** (mỗi băng chuyền lắp 3 góc: đỉnh, trái, phải để vừa phân loại kiện vừa kiểm tra móp/rách vỏ hộp 360° ở kích thước crop `64×64`).
- **Đường đi của một request:**
  1. 3 camera biên gửi 3 khung ảnh `uint8` + `parcel_id` qua gRPC/HTTP2 tới **`api-ingest-gateway`** (kiểm tra kích thước ảnh, giải mã metadata).
  2. Khung ảnh được đẩy vào hàng đợi (**Redis Streams**) để **`parcel-gpu-classifier`** (Triton/PyTorch FP16 + `channels_last` + GPU resize như S1, dynamic batching `batch ≤ 256`) phân loại & kiểm tra hư hại trên **NVIDIA Tesla T4**.
  3. Sau khi gom kết quả 3 góc ảnh thành 1 quyết định kiện (`10,000` kiện/s ở đỉnh), 70% kiện nội tỉnh đi thẳng cache bảng tuyến O(1); **30% kiện đa chặng** (`3,000 req/s` = **`load_share: 0.10`** của `30,000 frames/s`) đi qua **`route-scoring-worker`** (Python tính điểm tuyến).
  4. Mã máng gạt (`chute_id`) trả về PLC điều khiển cần gạt cơ khí.
- **Giả định tải & cơ sở tin cậy:**
  - **`λ_peak = 30,000 frames/s`** (`100` kho × `10` băng chuyền × `3` góc camera × `10` kiện/s trong khung giờ chốt đơn 18:00–22:00).
  - **`peak_to_avg = 4.0`** → **`λ_avg = 7,500 frames/s`** (~`648 triệu` khung ảnh/ngày).
  - **`SLO p95 = 200 ms`**: Băng chuyền chạy `2.0 m/s`, khoảng cách từ camera tới cần gạt là `0.8 m` → thời gian vật lý `400 ms`. Trừ `100 ms` cơ khí cần gạt và `100 ms` mạng biên–cụm, ngân sách còn lại cho toàn bộ hệ thống AI là **`≤ 200 ms` tại p95**.
  - **Kịch bản thay thế khi giả định sai:** Nếu tải đỉnh siêu sale gấp đôi (`60,000 frames/s`), tầng GPU tự mở rộng từ 3 lên **5–6× T4** (nằm trong `maxReplicaCount: 6` của KEDA `ScaledObject`), còn nếu sự cố mạng/GPU xảy ra có thể cắt 2 góc camera phụ (chỉ giữ góc đỉnh) để giảm tức thời **66%** tải GPU.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

| Bước xử lý | Tầng | Loại nút thắt | Bằng chứng trực tiếp từ S1 / S2 | Hệ quả thiết kế |
|---|---|---|---|---|
| Nhận ảnh gRPC, đẩy queue, trả PLC | `api-ingest-gateway` | **IO-bound** | **S2 (`matrix.json` & `autoscale_cpu_sim.json`):** W3 đạt **`7.52×`** (`async`) / **`7.95×`** (`threads`), còn **`policy_cpu` thất bại hoàn toàn (`p95 = 181 s`, CPU chỉ 15%)**. | Chạy async event loop (`uvicorn`/gRPC async), **không** dùng CPU HPA mà scale theo **`concurrency`**. |
| GPU resize + suy luận ResNet-18 FP16 | `parcel-gpu-classifier` | **GPU-bound** *(sẽ tụt 10.5× thành Data/Launch-bound nếu làm sai như baseline S1)* | **S1 (`results/s1.json` & `OPTIMISE.md`):** chuyển `uint8` + GPU `F.interpolate` + `batch=256` + `FP16` + `channels_last` đẩy throughput từ `1,853` lên **`19,539.8 img/s`** (`10.54×`), `p95 = 11.49 ms`, `T_cold = 0.597 s`. | Giữ nguyên kiến trúc tiền xử lý trên GPU, `num_workers = 2` (tránh `workers8` làm chậm `0.81×` ở S1), scale bằng KEDA **`queue_depth`**. |
| Tính điểm định tuyến đa chặng (10% lưu lượng khung) | `route-scoring-worker` | **CPU-bound (Pure Python, GIL)** | **S2 (`scale_w1_processes.json` & `shard.json`):** W1 giữ GIL (`threads = 0.93×`), `processes` fit Amdahl **`s = 0.367`** bão hòa ở `n=4` (`2.10×`, eff 52% → `n=8` rớt eff 26%); shard `crc32(parcel_id)` đạt **`imbalance = 1.02×`**. | Chạy **4 long-lived worker process/pod**, chia dữ liệu bằng `crc32(parcel_id) % n`, scale theo **CPU 70%**. |

---

## 3. Sizing (đối chiếu công thức, Little's Law và Headroom Cold Start)

Công thức kiểm chuẩn: `λ_tier = λ_peak × load_share`, `replicas_peak = ceil(λ_tier / (X × ρ))` (`ρ = 0.70`), định luật Little `L = λ_tier × W`, headroom `λ_tier × T_cold`.

| Tầng | `load_share` | `λ_tier` (RPS) | `X` (RPS/pod) | `ρ` | `replicas_peak` | `replicas_min` | `W` (s) | `L = λW` (in-flight) | `T_cold` (s) | `λ·T_cold` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-ingest-gateway` | 1.00 | 30,000 | 3,000 | 0.70 | **15** (`ceil(14.29)`) | 4 | 0.015 | **450.0** | 5.0 | 150,000 req |
| `parcel-gpu-classifier` | 1.00 | 30,000 | **19,539.75** | 0.70 | **3** (`ceil(2.19)`) | 2 | **0.0115** | **345.0** (~115/GPU) | **0.5973** | **17,920 frames** *(model warmup)* |
| `route-scoring-worker` | 0.10 | 3,000 | 500 | 0.70 | **9** (`ceil(8.57)`) | 3 | 0.025 | **75.0** | 8.0 | 24,000 req |

- **Kiểm tra ngân sách độ trễ end-to-end (SLO p95 ≤ 200 ms):**
  - Nhánh nhanh (70% kiện nội tỉnh): `15 ms` (ingest) + `15 ms` (dynamic batch wait) + **`11.5 ms`** (GPU ResNet-18 FP16 p95 đo thật) + `10 ms` (nội bộ cụm) = **`51.5 ms`** (rất dư biên so với `200 ms`!).
  - Nhánh đa chặng (30% kiện): `51.5 ms` + `25 ms` (route scoring) = **`76.5 ms`** (< `200 ms`).
- **Phân biệt hai mức Cold Start ở tầng GPU:**
  - **Model/GPU warmup đo thật ở S1 (`T_cold = 0.597 s`):** `λ_peak × 0.597 = 17,920` frames — với `replicas_min = 2` GPU đang nóng (`39,079 img/s` công suất đỉnh tuyệt đối), 2 GPU đã đủ gánh trọn `30,000 frames/s` trong suốt pha mở rộng pod thứ 3 mà **không tạo tồn đọng** (khớp với kết quả S2 `p95_wait = 0.0 s` khi `T_cold = 0.597 s`).
  - **Pod container startup thực tế trên Kubernetes (~15–20 s nếu node chưa warm image):** Nếu tải đột biến vượt `40,000 frames/s` cần mở thêm pod thứ 4 trên node mới, `Δλ × 20 s` có thể lớn — nên KEDA kết hợp thêm **cron pre-warm** 5 phút trước giờ cao điểm 18:00 và `stabilizationWindowSeconds: 180` chống scale-down sớm (bài học S2 trên bộ test `T_cold = 10–40 s`).
- *(Ghi chú LLM: ứng dụng dùng CNN ResNet-18 ~22 MB FP16 + activations < 1 GB / 15.36 GB VRAM T4, không dùng LLM nên không có KV cache).*

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  Cam["3,000 Camera băng chuyền\n(100 kho x 10 lane x 3 góc, uint8 64x64)"] -->|gRPC / HTTP2| GW["Tier 1: api-ingest-gateway\nDeployment (4..15 pods)\nScale: concurrency"]
  GW -->|enqueue uint8| Q[("Redis Streams Queue\n(buffer + backpressure)")]
  Q -->|dynamic batch <= 256| GPU["Tier 2: parcel-gpu-classifier\nInferenceService / Deployment\n2..3x NVIDIA T4 (dedicated, 19.5k img/s)\nScale: KEDA queue_depth + cron"]
  GPU -->|70% nội tỉnh: O1 cache| PLC["PLC Cần gạt băng chuyền\n(SLO p95 <= 200 ms)"]
  GPU -->|30% đa chặng (load_share 0.10)\ncrc32 parcel_id % N| RW["Tier 3: route-scoring-worker\nDeployment (3..9 pods x 4 proc)\nScale: HPA CPU 70%"]
  RW --> PLC

  subgraph Obs["Giám sát & Autoscaling"]
    Prom["Prometheus + DCGM Exporter"]
    KEDA["KEDA ScaledObject\n(queue_depth + cron + 180s cooldown)"]
    Prom --> KEDA
    KEDA -.-> GPU
  end
```

- **Tín hiệu scale từng tầng:**
  - `api-ingest-gateway`: **`concurrency`** — không dùng CPU vì IO-bound CPU rất thấp (S2 chứng minh CPU chỉ đạt 15% khi bão hòa).
  - `parcel-gpu-classifier`: **`queue_depth`** (KEDA đọc `parcel_inbound_queue_depth` + lịch `cron` 17:55–22:05) — không dùng CPU HPA vì GPU bận 100% nhưng CPU host vẫn thấp.
  - `route-scoring-worker`: **`cpu`** (HPA 70%) — hợp lý vì công việc Python thuần là CPU-bound thực sự.

---

## 5. Chiến lược GPU & Quota nhiều nhóm

- **Loại & số lượng GPU:** **NVIDIA Tesla T4 (`sm_75`, 15.36 GB VRAM, FP16 Tensor Cores)** — `replicas_min = 2` GPU, `replicas_peak = 3` GPU (`maxReplicaCount = 6` khi đột biến 2×).
- **Chế độ chia sẻ: `dedicated` (1 GPU nguyên vẹn / 1 replica):**
  - **Không dùng MIG:** Tesla T4 (`sm_75`) không hỗ trợ MIG phần cứng (chỉ có từ Ampere A100/A30/H100).
  - **Không dùng Time-Slicing hay MPS:** Ở đỉnh 30,000 frames/s, mỗi GPU gánh ~`10,000–13,678 img/s` (~51–70% công suất) với yêu cầu giữ chặt p95 ổn định. Time-slicing gây latency spike do context-switch; MPS dùng chung fault domain (1 lỗi CUDA/OOM có thể làm sập các container khác cùng GPU).
- **Quota giữa các team (Kueue / ResourceQuota):**
  - Cụm GPU chung có **6× T4**:
    - **Serving (`parcelsort-prod`):** Guaranteed `nominalQuota = 4× T4` (ưu tiên cao, không bị preempt), cứng `ResourceQuota = 6× T4` tối đa khi burst.
    - **Training/Retrain (`parcelsort-train`):** `nominalQuota = 2× T4`, được **mượn (`borrowing`)** thêm 2× T4 nhàn rỗi ngoài khung 18:00–22:00 qua Kueue Cohort và tự động nhả (`reclaimWithinCohort: LowerPriority`) khi Serving mở rộng.

---

## 6. Manifest Kubernetes (`submission/s3/manifests/`)

3 file manifest hợp lệ, đã kiểm qua `python run.py s3 check`:
1. [`01-gpu-classifier-deployment.yaml`](manifests/01-gpu-classifier-deployment.yaml): `Deployment` + `Service` + `PodDisruptionBudget` (`minAvailable: 2`), `nvidia.com/gpu: 1` (số nguyên), `startupProbe` + `readinessProbe` (`/v2/health/ready` chỉ đạt sau khi load model FP16 + warmup `0.597 s` xong), `preStop` sleep 10s graceful drain.
2. [`02-keda-scaledobject.yaml`](manifests/02-keda-scaledobject.yaml): KEDA `ScaledObject` theo `parcel_queue_depth` (`threshold: "1500"` ~ 77 ms tồn đọng ở tốc độ `19,540 img/s`) + `cron` pre-warm 17:55–22:05 + `stabilizationWindowSeconds: 180`.
3. [`03-route-worker-and-quota.yaml`](manifests/03-route-worker-and-quota.yaml): `Deployment` cho `route-scoring-worker` (4 long-lived Python worker/pod theo S2) + `HPA` CPU 70% + `ResourceQuota` cô lập 6 GPU cho `parcelsort-prod`.

---

## 7. Khi nó hỏng (4 kịch bản đặc thù)

| # | Tình huống hỏng đặc thù | Phát hiện sớm bằng metric | Phản ứng & giảm tác động |
|---|---|---|---|
| **F1** | **Bão burst 3× khi container GPU mới đang khởi chạy (~15–20 s node/pod cold start cộng thêm 0.597 s model warmup):** Hàng đợi phình nhanh đe dọa SLO 200 ms. | `parcel_queue_depth > 4,500` hoặc `queue_oldest_item_age_ms > 40 ms` liên tục 5 s; KEDA `pending_pods > 0`. | Duy trì `replicas_min = 2` GPU nóng (`39k img/s` công suất tức thời), pre-warm 3 GPU trước 18:00 bằng cron; nếu tuổi queue > 60 ms, tự động hạ cấp chỉ giữ camera góc đỉnh (bỏ 2 góc phụ → cắt tức thì 66% tải GPU). |
| **F2** | **Lỗi phần cứng `CUDA Xid` hoặc OOM do ảnh hỏng (poison pill):** 1 trong 3 pod T4 sập, mất 33% công suất đỉnh. | `DCGM_FI_DEV_XID_ERRORS > 0`, `readinessProbe` lỗi, gRPC `503/DeadlineExceeded > 0.5%`. | Gateway lọc kích thước `≤ 64×64 uint8 / ≤ 128 KB` trước khi enqueue; K8s tái tạo pod trên node khác; `PodDisruptionBudget` giữ ≥ 2 T4 tiếp tục gánh `30,000 frames/s` (ở mức tải ngắn hạn ~77% công suất) không đứt quãng. |
| **F3** | **Lệch tải theo kho (HCM/HN chiếm 70% lưu lượng chốt ca):** Chia shard theo mã kho làm 1 worker `route-scoring` quá tải. | `max_worker_queue / mean_worker_queue > 1.25`, `route_scoring_p95_ms > 50 ms`, độ lệch CPU giữa các pod > 30%. | Shard theo `crc32(parcel_id) % N` (S2 chứng minh `imbalance = 1.02×`, 0 mất/trùng); kích hoạt timeout 40 ms fallback sang bảng tuyến mặc định tại cache. |
| **F4** | **Bụi/mờ 1 ống kính camera (silent failure):** Latency GPU vẫn đẹp (`11.49 ms`) nhưng softmax tụt `< 0.60`, làm tràn máng loại thủ công. | `low_confidence_rate_by_camera > 8%` trong 2 phút theo từng `camera_id` và KL-divergence phân bố lớp dự đoán. | Bắn cảnh báo đích danh `camera_id` cho kỹ thuật viên kho vệ sinh ống kính; tự động tổng hợp kết quả từ 2 góc camera sạch còn lại của cùng băng chuyền và lưu mẫu ảnh lỗi để kiểm định tái huấn luyện. |

---

## 8. Chi phí và phương án rẻ hơn (kèm điểm hòa vốn)

### 8.1. Chi phí phương án chính (Cloud On-Demand · 2–3× NVIDIA T4)
- Đơn giá tham khảo 1× NVIDIA T4 on-demand (`g4dn.xlarge` / GCP T4): **`$0.55 / GPU-giờ`**.
- **GPU-giờ/ngày:**
  - Mức tối thiểu (`replicas_min = 2` chạy 24h): **`48.0 GPU-giờ/ngày`** (`$26.40/ngày`).
  - Mức đỉnh tối đa (`replicas_peak = 3` chạy 24h): **`72.0 GPU-giờ/ngày`** (`$39.60/ngày`).
  - Thực tế theo lịch KEDA (4h đỉnh × 3 GPU + 20h thường × 2 GPU): **`52.0 GPU-giờ/ngày`** (`$28.60/ngày` riêng GPU ≈ `$858/tháng`).
- **Tầng CPU (`api-ingest-gateway` 4–15 pods + `route-scoring-worker` 3–9 pods + Redis/monitoring):** ~`$36.00/ngày` (`~$1,080/tháng`).
- **Tổng chi phí vận hành:** ~`$64.60/ngày` (`~$1,938/tháng`) cho **`648,000,000`** khung ảnh/ngày (`λ_avg = 7,500 frames/s`).
- **Chi phí trên mỗi 1,000 request (khung ảnh):** `$64.60 / 648,000 ≈ $0.0000997` → **`$0.0001 / 1,000 request`** (riêng chi phí GPU chỉ **`$0.000044 / 1,000 request`** nhờ throughput cực cao `19,540 img/s` từ tối ưu S1!).

### 8.2. So sánh 2 phương án rẻ hơn & điểm hòa vốn

| Phương án | Chi phí ước tính / tháng | Chi phí / 1k req | Cái giá phải trả (Trade-off) |
|---|---:|---:|---|
| **PA 1 (Chính): Cloud On-Demand T4 (FP16)** | ~$1,938 | $0.00010 | Không tốn CAPEX ban đầu, SLA cao, scale 2× tức thì mùa siêu sale. |
| **PA 2 (Rẻ hơn ~25% tổng / ~50% GPU): 1× On-Demand + Spot T4 + TensorRT INT8** | ~$1,450 (riêng GPU ~$420) | $0.000075 | Spot có nguy cơ bị thu hồi sau 30–120 s (cần fallback 1× On-Demand + cắt 2 góc phụ tạm thời); INT8 đòi hỏi pipeline calibration và giám sát `agreement` drift khi đổi ánh sáng kho. |
| **PA 3 (On-Premise Edge): 1 server 2× RTX 4090/L4 + CPU node nội bộ** | CAPEX $12,000 + OPEX ~$250/tháng | $0.000013 *(sau hoàn vốn)* | Phải tự vận hành phần cứng, dự phòng nguồn/mạng 24/7; khó scale gấp đôi tức thời nếu sản lượng đột biến mùa 11.11/Tết. |

- **Điểm hòa vốn (Break-even) giữa Cloud On-Demand (PA 1) và On-Premise (PA 3):**
  $$\text{Tháng hòa vốn} = \frac{\$12,000}{\$1,938 - \$250} \approx \mathbf{7.1\text{ tháng}}$$
- **Khuyến nghị:** Triển khai **PA 1** kết hợp thí điểm **Spot + INT8 (PA 2)** trong 6 tháng đầu để xác nhận sản lượng thực tế; khi tải nền toàn quốc ổn định trên 8 tháng, chuyển tải nền (`2× GPU` + cụm CPU nền) sang **On-Premise (PA 3)** và giữ Cloud cho phần burst mùa sale (mô hình Hybrid Cloud).
