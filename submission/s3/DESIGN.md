# Thiết kế Scale 100× · LogiX-VN ParcelSort AI

> **Bằng chứng đầu vào:**
> - **Từ S1 (`results/s1.json` — khai rõ dùng fixture dự phòng `fixtures/s1_example.json`, `valid: false`):** `X_gpu_img_s = 2,500.0 img/s` (ResNet-18 64×64 FP16, `batch = 256`, `p50 = 95 ms`, `p95 = 110 ms`, `T_cold = 20.0 s` trên 1× NVIDIA T4).
> - **Từ S2 (`results/s2.json` — đo thật trên laptop cục bộ):** Ma trận song song (`w3/async = 7.52×`, `w3/threads = 7.95×`, `w1/processes` Amdahl `s = 0.367` bão hòa tại `n = 4`), shard `crc32(parcel_id) % n` đạt `imbalance = 1.02×` (0 mất/trùng), và autoscaler `policy_queue` giảm `p95_wait` từ **`181.0 s`** (`policy_cpu`) xuống **`8.0 s`** (chi phí giảm **23.3×**).
> - Toàn bộ con số dưới đây khớp tuyệt đối với `submission/s3/design.yaml` và 3 manifest trong `submission/s3/manifests/`.

---

## 1. Ứng dụng và tải

- **Người dùng & bài toán:** Hệ thống **LogiX-VN ParcelSort AI** phục vụ vận hành tự động tại **50 trung tâm khai thác** của LogiX-VN (tăng 100× so với giai đoạn pilot 1 kho × 5 băng chuyền = 50 RPS). Tổng cộng **500 camera công nghiệp** (50 kho × 10 băng chuyền) chụp ảnh kiện hàng (crop `64×64` px) khi đi qua cảm biến quang học.
- **Đường đi của một request:**
  1. Camera biên gửi ảnh `uint8` + `parcel_id` qua gRPC/HTTP2 tới **`api-ingest-gateway`** (kiểm tra kích thước ảnh, giải mã metadata, kiểm tra cache tuyến nội tỉnh).
  2. Ảnh được đẩy vào hàng đợi vào (**Redis Streams / inference queue**) để **`parcel-gpu-classifier`** (Triton/PyTorch dynamic batching trên NVIDIA T4) phân loại nhóm kiện hàng & sàng lọc hư hại vỏ hộp.
  3. Khoảng **25%** kiện hàng thuộc nhóm đa chặng/ưu tiên đi tiếp qua **`route-scoring-worker`** (Python tính điểm tối ưu tuyến theo thời gian thực); 75% còn lại dùng bảng định tuyến cache O(1).
  4. Quyết định số máng gạt (`chute_id`) được trả về PLC điều khiển cần gạt cơ khí.
- **Giả định tải & cơ sở tin cậy:**
  - **`λ_peak = 5,000 RPS`**: 500 camera × 10 kiện/giây trong khung cao điểm 18:00–22:00 (sau giờ chốt đơn thương mại điện tử).
  - **`peak_to_avg = 4.0`** → **`λ_avg = 1,250 RPS`** (tổng ~`108 triệu` kiện/ngày).
  - **`SLO p95 = 200 ms`**: Băng chuyền chạy `2.0 m/s`, khoảng cách từ camera tới cần gạt là `0.8 m` → thời gian vật lý chỉ `400 ms`. Trừ `100 ms` đóng mở cơ khí cần gạt và `100 ms` truyền mạng biên–cụm, ngân sách còn lại cho toàn bộ hệ thống AI là **`≤ 200 ms` tại p95**.
  - **Kịch bản thay thế khi giả định sai:** Nếu tải đỉnh thực tế gấp **2×** giả định (`10,000 RPS` trong siêu sale 11.11/12.12), tầng GPU tăng tuyến tính từ 3 lên **6× T4** (nằm trong `maxReplicaCount: 6` đã khai báo ở KEDA `ScaledObject`), còn tầng ingest và route-worker tăng lên 12 pod CPU.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

| Bước xử lý | Tầng | Loại nút thắt | Bằng chứng từ S1 / S2 | Hệ quả thiết kế |
|---|---|---|---|---|
| Nhận ảnh gRPC, đẩy queue, trả PLC | `api-ingest-gateway` | **IO-bound** | **S2 (`matrix.json`):** W3 (IO-bound) đạt **`7.52×`** với `async` và **`7.95×`** với `threads`, nhưng **`policy_cpu` thất bại (`p95 = 181 s`, CPU chỉ 15%)**. | Dùng async event loop (`uvicorn`/gRPC async), tuyệt đối **không** scale theo CPU mà scale theo **concurrency** (in-flight requests). |
| Resize/normalize + suy luận ResNet-18 | `parcel-gpu-classifier` | **GPU-bound** (nếu không xử lý data tốt sẽ bị Data-bound) | **S1 (`s1.json` & `OPTIMISE.md`):** truyền `uint8` qua PCIe + GPU resize + FP16 batching đạt **`X_gpu = 2,500 img/s`**, `p95 = 110 ms`, `T_cold = 20.0 s`. | Đẩy resize/normalize vào GPU trong `infer_step`; dùng dynamic batching (`batch ≤ 256`, `max_batch_delay ≤ 15 ms`) và scale theo **`queue_depth`**. |
| Tính điểm định tuyến đa chặng (25% lưu lượng) | `route-scoring-worker` | **CPU-bound (Pure Python, GIL)** | **S2 (`scale_w1_processes.json` & `shard.json`):** W1 giữ GIL (`threads = 0.93×`), dùng `processes` fit Amdahl **`s = 0.367`**, bão hòa từ `n=4` (`2.10×`, eff 52%) sang `n=8` (`2.11×`, eff 26%); shard theo `crc32(parcel_id)` đạt **`imbalance = 1.02×`**. | Chạy **4 long-lived worker process/pod** (không spawn theo request), chia shard bằng `crc32(parcel_id) % n`, scale theo **CPU 70%**. |

---

## 3. Sizing (đối chiếu từng tầng, định luật Little và Headroom Cold Start)

Công thức kiểm chuẩn cho từng tầng:
- Lưu lượng vào tầng: `λ_tier = λ_peak × load_share`
- Số replica ở đỉnh: `replicas_peak = ceil(λ_tier / (X × ρ))` (với `ρ = 0.70`)
- Định luật Little: `L = λ_tier × W` (số request đang xử lý đồng thời)
- Headroom cold start: `H_cold = λ_tier × T_cold`

| Tầng | `load_share` | `λ_tier` (RPS) | `X` (RPS/pod) | `ρ` | `replicas_peak` | `replicas_min` | `W` (s) | `L = λW` (in-flight) | `T_cold` (s) | `λ·T_cold` (burst buffer) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-ingest-gateway` | 1.00 | 5,000 | 1,250 | 0.70 | **6** (`ceil(5.71)`) | 2 | 0.015 | **75.0** | 5.0 | 25,000 req |
| `parcel-gpu-classifier` | 1.00 | 5,000 | 2,500 | 0.70 | **3** (`ceil(2.86)`) | 2 | 0.110 | **550.0** (~183/GPU) | 20.0 | **100,000 req** |
| `route-scoring-worker` | 0.25 | 1,250 | 300 | 0.70 | **6** (`ceil(5.95)`) | 2 | 0.025 | **31.25** | 8.0 | 10,000 req |

- **Kiểm tra ngân sách độ trễ end-to-end (p95 ≤ 200 ms):**
  - Nhánh nhanh (75% kiện): `15 ms` (ingest + cache) + `15 ms` (queue/dynamic batch wait) + `110 ms` (GPU ResNet-18 p95) + `10 ms` (nội bộ cụm) = **`150 ms`** (< 200 ms).
  - Nhánh đa chặng (25% kiện): `150 ms` + `25 ms` (route scoring) = **`175 ms`** (< 200 ms, còn 25 ms biên an toàn).
- **Ý nghĩa của `λ·T_cold = 100,000 req` ở tầng GPU:**
  - Nếu hệ thống chỉ chạy `replicas_min = 1` GPU (`2,500 img/s`) và tải nhảy vọt lên `5,000 RPS`, trong `T_cold = 20 s` chờ pod GPU mới Ready sẽ tồn đọng `(5,000 - 2,500) × 20 = 50,000` ảnh → độ trễ hàng đợi nhảy vọt lên 10+ giây (tương tự hiện tượng `p95_wait = 8.0 s` đã đo ở S2!).
  - Do đó thiết kế duy trì **`replicas_min = 2` GPU** (công suất tối đa `5,000 img/s` tức thời, đủ hấp thụ pha tăng tốc ngắn) kết hợp **KEDA cron pre-warming lên 3 GPU trước khung 18:00**.
- *(Ghi chú LLM: ứng dụng này dùng CNN ResNet-18 ~45 MB weights FP16 + ~400 MB activations tại batch 256, tổng VRAM ~1.2 GB / 16 GB T4 — không dùng LLM nên không có KV cache).*

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  Cam["500 Camera băng chuyền\n(50 kho, uint8 64x64)"] -->|gRPC / HTTP2| GW["Tier 1: api-ingest-gateway\nDeployment (2..6 pods)\nScale: concurrency"]
  GW -->|enqueue uint8| Q[("Redis Streams Queue\n(buffer + backpressure)")]
  Q -->|dynamic batch <= 256| GPU["Tier 2: parcel-gpu-classifier\nInferenceService / Deployment\n2..3x NVIDIA T4 (dedicated)\nScale: KEDA queue_depth + cron"]
  GPU -->|75% nội tỉnh: O1 cache| PLC["PLC Cần gạt băng chuyền\n(SLO p95 <= 200 ms)"]
  GPU -->|25% đa chặng\ncrc32 parcel_id % N| RW["Tier 3: route-scoring-worker\nDeployment (2..6 pods x 4 proc)\nScale: HPA CPU 70%"]
  RW --> PLC

  subgraph Obs["Giám sát & Autoscaling"]
    Prom["Prometheus + DCGM Exporter"]
    KEDA["KEDA ScaledObject\n(queue_depth + cron + 180s cooldown)"]
    Prom --> KEDA
    KEDA -.-> GPU
  end
```

- **Tín hiệu scale cho từng tầng:**
  - **`api-ingest-gateway`:** `concurrency` (in-flight requests/pod). Không dùng CPU vì IO-bound CPU rất thấp (S2 chứng minh CPU chỉ đạt 15% khi 100% bận).
  - **`parcel-gpu-classifier`:** **`queue_depth`** (qua KEDA đọc độ sâu Redis Stream / metric `parcel_queue_depth` kết hợp lịch `cron` trước 18:00), với **`stabilizationWindowSeconds: 180`** (cooldown chống scale-down sớm để không trả lặp `T_cold = 20 s` như bài học S2). **Không dùng CPU HPA** vì pod GPU có thể đầy VRAM/hàng đợi nhưng CPU host vẫn dưới 20%.
  - **`route-scoring-worker`:** **`cpu`** (HPA 70%) vì công việc Python thuần là CPU-bound thực sự; CPU phản ánh tuyến tính mức bão hòa của 4 process/pod.

---

## 5. Chiến lược GPU & Quota nhiều nhóm

- **Loại & số lượng GPU:** **NVIDIA Tesla T4 (16 GB VRAM, Turing `sm_75`, FP16 Tensor Cores)** — `replicas_min = 2` GPU, `replicas_peak = 3` GPU (tối đa `maxReplicaCount = 6` khi đột biến 2×).
- **Chế độ chia sẻ: `dedicated` (1 GPU nguyên vẹn / 1 replica):**
  - **Vì sao KHÔNG dùng MIG?** Tesla T4 (`sm_75`) **không hỗ trợ MIG phần cứng** (MIG chỉ có từ Ampere A100/A30/H100 trở lên).
  - **Vì sao KHÔNG dùng Time-Slicing hay MPS cho tầng serving thời gian thực?** Ở tải đỉnh mỗi T4 đã chạy `70%` công suất (`1,750 / 2,500 img/s`) với ngân sách p95 cực chặt (`110 ms` trong tổng `200 ms`). Time-slicing gây context-switch latency spike phá vỡ p95; MPS dùng chung fault domain (một container lỗi OOM có thể kéo sập toàn bộ các tiến trình chia sẻ GPU đó).
- **Chia sẻ cụm & Quota giữa các team (Kueue / ResourceQuota):**
  - Cụm GPU chung có **6× T4** phục vụ 2 nhóm:
    1. **Team Serving (`namespace: parcelsort-prod`)**: được đảm bảo (**guaranteed nominalQuota = 4× T4**, mức ưu tiên cao, **không bị preempt**).
    2. **Team ML Training/Retrain (`namespace: parcelsort-train`)**: nominalQuota = 2× T4, có thể **mượn (`borrowing`)** tối đa 2× T4 nhàn rỗi ngoài giờ cao điểm (00:00–17:30) qua **Kueue Cohort**, nhưng cấu hình **`preemption: reclaimWithinCohort: LowerPriority`** để tự động nhả GPU ngay khi Serving scale lên đỉnh 18:00.

---

## 6. Manifest Kubernetes (`submission/s3/manifests/`)

Bộ 3 file manifest cho tầng trọng yếu và quản trị tài nguyên:
1. [`01-gpu-classifier-deployment.yaml`](manifests/01-gpu-classifier-deployment.yaml): `Deployment`, `Service` và `PodDisruptionBudget` cho `parcel-gpu-classifier`. Yêu cầu `nvidia.com/gpu: 1` (số nguyên), có `startupProbe` + `readinessProbe` (`/v2/health/ready` chỉ trả 200 sau khi load weights FP16 và warmup batch đầu xong, ngăn K8s đẩy traffic vào pod đang cold start), `preStop` sleep 10s + `terminationGracePeriodSeconds: 45` để drain request sạch khi scale-down.
2. [`02-keda-scaledobject.yaml`](manifests/02-keda-scaledobject.yaml): KEDA `ScaledObject` scale theo `parcel_queue_depth` (tương ứng bài học `policy_queue` ở S2) + `cron` pre-warm trước 18:00, kèm `stabilizationWindowSeconds: 180` chống thrashing cold start.
3. [`03-route-worker-and-quota.yaml`](manifests/03-route-worker-and-quota.yaml): `Deployment` + `HPA` cho `route-scoring-worker` (4 long-lived Python worker/pod theo đường Amdahl S2) và `ResourceQuota` cô lập quota GPU cho namespace production.

---

## 7. Khi nó hỏng (4 kịch bản đặc thù của ParcelSort AI)

| # | Tình huống hỏng đặc thù | Phát hiện bằng metric nào (sớm) | Phản ứng & giảm thiểu tác động |
|---|---|---|---|
| **F1** | **Bão cold start khi sale bùng nổ đột ngột (3× tải):** Lưu lượng vọt nhanh hơn `T_cold = 20 s`, hàng đợi phình tới 100k ảnh làm vỡ SLO 200 ms của cần gạt. | `parcel_queue_depth > 1,500` hoặc `queue_oldest_item_age_ms > 40 ms` liên tục 5 s; `kube_pod_status_ready == 0` với pod đang `Starting`. | Duy trì `replicas_min = 2` GPU ấm; pre-warm bằng KEDA cron 5 phút trước 18:00; nếu tuổi queue > 60 ms, tự động hạ cấp (graceful degradation) bỏ qua bước sàng lọc hư hại vỏ hộp, chỉ giữ phân loại tuyến cốt lõi bằng mã vạch. |
| **F2** | **Lỗi phần cứng GPU (`CUDA Xid`) hoặc OOM do ảnh camera hỏng (poison pill):** 1 trong 3 pod T4 bị CrashLoop, mất 33% công suất GPU ngay giờ cao điểm. | `DCGM_FI_DEV_XID_ERRORS > 0`, `readinessProbe` lỗi liên tiếp, tỉ lệ gRPC `503/DeadlineExceeded > 0.5%`. | Gateway lọc cứng kích thước ảnh (`≤ 64×64 uint8`, `≤ 128 KB`) trước khi đẩy queue để chặn poison pill; K8s cô lập/tái tạo pod trên node khác; 2 pod còn lại giảm `max_batch_delay` từ 15 ms xuống 5 ms để giữ p95 ổn định trong lúc thay thế. |
| **F3** | **Lệch tải cục bộ theo kho (HCM/HN chiếm 70% lưu lượng chốt ca):** Nếu chia shard theo mã kho, 1 worker `route-scoring` nghẽn cục bộ trong khi các worker khác rảnh. | `max_worker_queue / mean_worker_queue > 1.25` hoặc `route_scoring_p95_ms > 50 ms` kèm độ lệch CPU giữa các pod > 30%. | Áp dụng khóa chia `crc32(parcel_id) % N` (S2 đã chứng minh `imbalance = 1.02×`, 0 mất/trùng); kích hoạt timeout 40 ms fallback sang bảng tuyến mặc định tại cache để không chặn cần gạt. |
| **F4** | **Bụi/mờ ống kính camera tại 1 băng chuyền (silent failure):** Latency và GPU hoàn toàn bình thường nhưng xác suất softmax ResNet-18 tụt mạnh (`< 0.60`), làm tràn máng loại thủ công. | Metric ứng dụng `low_confidence_rate_by_camera > 8%` trong cửa sổ 2 phút (gắn nhãn `camera_id`) và theo dõi KL-divergence phân bố lớp dự đoán. | Bắn cảnh báo đích danh `camera_id` tới kỹ thuật viên kho lau ống kính; tự động chuyển riêng băng chuyền đó sang chế độ định tuyến theo mã vạch và lưu mẫu ảnh lỗi phục vụ kiểm định tái huấn luyện. |

---

## 8. Chi phí và phương án rẻ hơn (kèm điểm hòa vốn)

### 8.1. Chi phí phương án chính (Cloud On-Demand · 2–3× NVIDIA T4)
- Đơn giá GPU tham khảo (`g4dn.xlarge` / T4 on-demand): **`$0.55 / GPU-giờ`**.
- **GPU-giờ/ngày:**
  - Mức tối thiểu (`replicas_min = 2` chạy 24h): **`48.0 GPU-giờ/ngày`** (`$26.40/ngày`).
  - Mức đỉnh tối đa (`replicas_peak = 3` chạy cả 24h): **`72.0 GPU-giờ/ngày`** (`$39.60/ngày`).
  - Thực tế theo lịch KEDA (4h đỉnh × 3 GPU + 20h thường × 2 GPU): **`52.0 GPU-giờ/ngày`** (`$28.60/ngày` riêng GPU ≈ `$858/tháng`).
- **Tầng CPU (`api-ingest-gateway` + `route-scoring-worker` + Redis/monitoring):** ~`$14.00/ngày` (`~$420/tháng`).
- **Tổng chi phí vận hành:** `~$42.60/ngày` (`~$1,278/tháng`) cho `108,000,000` request/ngày (`λ_avg = 1,250 RPS`).
- **Chi phí trên mỗi 1,000 request:** `$42.60 / 108,000 ≈ $0.000394` → ghi **`$0.0004 / 1,000 request`** (tính riêng GPU là `$0.000265 / 1,000 request`).

### 8.2. So sánh với 2 phương án rẻ hơn & điểm hòa vốn

| Phương án | Chi phí ước tính / tháng | Chi phí / 1k req | Cái giá phải trả (Trade-off) |
|---|---:|---:|---|
| **PA 1 (Chính): Cloud On-Demand T4 (FP16)** | ~$1,278 | $0.00040 | Đắt nhất trong 3 PA, nhưng SLA cao, không tốn CAPEX ban đầu, scale 2× dễ dàng mùa sale. |
| **PA 2 (Rẻ hơn ~40%): Hybrid 1× On-Demand + Spot T4 + TensorRT INT8** | ~$760 (riêng GPU ~$380) | $0.00024 | Spot có nguy cơ bị cloud thu hồi với thông báo 30–120 s (cần fallback sang 1× On-Demand + node replacement nhanh); lượng tử hóa INT8 cần pipeline calibration và theo dõi sai lệch độ chính xác (`agreement` có thể giảm 0.3–0.8% khi ánh sáng kho đổi). |
| **PA 3 (On-Premise Edge): 1 server 2× RTX 4090/L4 tại DC nội bộ** | CAPEX $12,000 + OPEX ~$200/tháng | $0.00006 (sau hoàn vốn) | Phải tự vận hành phần cứng, bảo hành 24/7 và dự phòng mất điện/mạng; khó mở rộng tức thời nếu lưu lượng mùa sale vượt gấp đôi công suất phần cứng đã mua. |

- **Điểm hòa vốn (Break-even) giữa Cloud On-Demand (PA 1) và On-Premise (PA 3):**
  $$\text{Tháng hòa vốn} = \frac{\$12,000}{\$1,278 - \$200} \approx \mathbf{11.1\text{ tháng}}$$
- **Khuyến nghị lộ trình:** Giai đoạn 6 tháng đầu triển khai **PA 1** kết hợp thí điểm **TensorRT INT8 + Spot (PA 2)** cho tầng mở rộng đỉnh để cắt ~40% chi phí mà không chịu rủi ro CAPEX; chỉ đầu tư **PA 3 (On-Premise)** cho tải nền cố định (`1,250 RPS`) sau khi sản lượng toàn quốc ổn định trên 12 tháng.
