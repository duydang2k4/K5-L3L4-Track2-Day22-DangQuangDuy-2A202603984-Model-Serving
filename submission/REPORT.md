# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: DangQuangDuy, 1 người · Máy: Lenovo 82K1, Intel Core i5-11300H, RAM 16 GB (15,8 GiB), Intel Iris Xe và NVIDIA GeForce GTX 1650 4 GB · Engine: llama.cpp 1.1.1-dev b13070 (b40e0def7), Windows 11. KV đối chiếu bằng Vulkan; prompt, quant và sweep đo lại bằng CUDA sau khi Vulkan báo `ErrorDeviceLost`. Kết quả CPU trước đó được lưu trong `results/logs/cpu-results-2026-12-08/`.
Model: Qwen3-1.7B · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng llama.cpp b13070 CUDA với **Qwen3-1.7B-Q4_K_M**, `-np 1`, đặt khối prompt cố định trước. Ở SLO TTFT p95 ≤ 2 s và ITL ≤ 100 ms, knee theo TTFT là **1,086 request/s**; tại điểm đó TTFT p95 1,806 s, ITL p95 của trung bình từng request 17,3 ms, goodput 1,025 request/s (20/20 request đáp ứng cả hai ngưỡng). Q4 qua gate trên CUDA và decode nhanh hơn Q8, nhưng same-top chỉ hơn ngưỡng 0,49 điểm phần trăm: nên xác nhận chất lượng trên tập lớn hơn trước khi triển khai thật.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1,086 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Với f16: bytes/token = 2 (K và V) × layers × KV heads × head dimension × 2 byte. 0.6B và 1.7B: 114.688 B/token; 4B và 8B: 147.456 B/token; 14B: 163.840 B/token. Với Qwen3-1.7B và `-c 4096`, f16: tính 448,00 MiB, server 448,00 MiB, lệch 0,00%; q8_0: tính 238,00 MiB, server 238,00 MiB, lệch 0,00%. Bộ nhớ tính khớp vì kiến trúc Qwen3 phù hợp công thức attention chuẩn và phép tính q8_0 tính cả overhead của block quantization.

## 2 · Thứ tự prompt

Dự đoán trước khi đo (Codex đề xuất): A sẽ có TTFT thấp hơn B vì prefix cố định được cache; reuse 256 khó khôi phục cache của B khi token thời gian ở đầu bị thay đổi. Thực đo CUDA, 20 lượt/biến thể, `-np 1`: A/reuse 0 có TTFT trung vị 187 ms, cache_n 2.990, prompt_n 42; B/reuse 0 là 9.653 ms, cache_n 14, prompt_n 3.018; B/reuse 256 là 9.591 ms, cache_n 14, prompt_n 3.018. Dự đoán được hỗ trợ: B chậm hơn A khoảng 51,6 lần; reuse 256 không khôi phục prefix cache. Các phép đo GPU Vulkan trước đó bị lỗi và không được đưa vào bảng này; phép đo CPU trước khi chuyển sang CUDA được lưu riêng.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng ghi trước khi đo trong `submission/gate.json`: mean KLD ≤ 0,05; same-top ≥ 90%; giảm điểm tiếng Việt ≤ 5 điểm phần trăm. Mục tiêu là giới hạn sai khác phân phối và mức giảm điểm trên 30 tác vụ; đây là ngưỡng thử nghiệm, không phải chứng nhận chất lượng sản phẩm.

Base logits được tự tạo trên CPU từ Qwen3-1.7B-BF16, `-c 512`, 8 chunk của `data/logix/kld_text.txt`. Hai bản quant được đo trên GTX 1650 bằng CUDA; tốc độ lặp 3 lần (mean ± độ lệch chuẩn). Điểm tiếng Việt so với Q8_0, file lớn nhất trong hai bản đo, không phải BF16.

| Model | GiB | tg128 token/s | pp512 token/s | mean KLD | same-top | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-1.7B-Q4_K_M | 1,03 | 86,9 ± 3,5 | 396,3 ± 0,3 | 0,018875 | 90,490% | 21 | Qua |
| Qwen3-1.7B-Q8_0 | 1,71 | 67,9 ± 0,2 | 391,1 ± 0,5 | 0,001370 | 96,716% | 22 | Qua |

Q4 nhanh hơn Q8 khoảng 27,9% ở decode; prefill chỉ hơn khoảng 1,3%. Cả hai qua cửa 1 và 3, song Q4 chỉ cao hơn ngưỡng same-top 0,49 điểm phần trăm và giảm 3,33 điểm phần trăm tiếng Việt so với Q8. Khi đo trước đó trên CPU, Q4 đạt same-top 89,461% và trượt ngưỡng 90%: kết luận sát biên nhạy với backend/độ chính xác số; cần đo lại rộng hơn trước khi ship. Không có tốc độ BF16 để kết luận về toàn bộ ladder.

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO ghi trước khi đo: TTFT p95 ≤ 2 s và ITL ≤ 100 ms. Dự đoán trước khi đo (Codex đề xuất): `-np 2` có thể đạt knee cao hơn `-np 1`, nhưng thêm slot đến `-np 4` có thể tăng ITL do chia sẻ năng lực tính toán.

Tải open-loop, 20 request/mức, cùng seed, cùng input/output, prefix được warm-up. Do lần gốc có lỗi và dừng sớm ở `-np 2`/`-np 4`, chúng tôi chạy thêm các rate thấp trong **một lượt server riêng**, rồi lặp riêng `-np 2` ở 0,724. `results/sweep.json` tổng hợp các điểm nguyên gốc, giữ nhãn `source_run`; các file `sweep-primary.json`, `sweep-low-rates.json` và `sweep-np2-repeat.json` giữ từng lượt gốc. Các điểm khác lượt có thể chịu điều kiện nhiệt/tải nền khác nhau.

| Slot | Rate (request/s) | TTFT p95 (s) | ITL p50 / p95 (ms)* | Lỗi / ổn định | Ghi chú |
|---:|---:|---:|---:|---|---|
| 1 | 0,724 | 1,54 | 16,2 / 16,4 | 0 / có | lượt gốc |
| 1 | 1,086 | 1,81 | 16,4 / 17,3 | 0 / có | knee; goodput 1,025/s |
| 1 | 1,448 | 2,51 | 16,7 / 18,1 | 0 / có | vượt TTFT |
| 1 | 1,810 | 4,44 | 17,0 / 20,7 | 0 / không | hàng chờ tăng |
| 1 | 2,172 | 5,35 | 16,7 / 18,7 | 0 / không | hàng chờ tăng |
| 2 | 0,2 / 0,3 / 0,4 / 0,55 | 0,64 / 1,34 / 1,56 / 1,81 | 16,9 / 30,4 tại 0,2; 24,1 / 24,9 tại 0,55 | 0 / có | lượt bổ sung |
| 2 | 0,724 | 1,49 | 30,8 / 31,7 | **17/20 timeout** / không | lượt gốc; p95 chỉ từ 3 request thành công, không đại diện |
| 2 | 0,724 | 1,52 | 24,4 / 31,5 | 0 / có | lượt lặp riêng; goodput 0,704/s |
| 2 | 1,086 / 1,448 | 4,17 / 6,41 | 25,9 / 28,8; 35,7 / 56,2 | 0 / có; 0 / không | lượt gốc; vượt TTFT |
| 4 | 0,2 | 1,00 | 81,1 / 214,4 | 0 / có | TTFT đạt nhưng ITL p95 vượt; goodput 0,118/s |
| 4 | 0,3 / 0,4 / 0,55 | 2,03 / 1,71 / 3,62 | 121,2 / 213,8; 117,7 / 160,7; 161,2 / 205,1 | 0 / có | ITL p95 đều vượt |
| 4 | 0,724 | 17,03 | 261,7 / 393,1 | 0 / không | lượt gốc; hàng chờ tăng |

\* ITL p50/p95 là phân vị của **ITL trung bình trên từng request**, không phải phân vị của mọi khoảng token riêng lẻ. Hàm `knee` của starter chỉ kiểm TTFT p95, lỗi và độ ổn định; knee TTFT sau tổng hợp là 1,086 / 0,55 / 0,2 request/s cho 1 / 2 / 4 slot. Với 2 slot, giá trị 0,55 là bảo thủ vì lần gốc tại 0,724 có lỗi dù lần lặp sau đạt; cần đo thêm để xác định knee chắc hơn. Với 4 slot, knee TTFT 0,2 **không đồng nghĩa qua cả SLO** vì ITL p95 214,4 ms và chỉ 12/20 request đạt cả hai ngưỡng. Điểm 0,4 có TTFT thấp hơn 0,3 là dao động của mẫu nhỏ, không dùng làm knee sau lần vượt đầu tiên. Dự đoán 2 slot thắng không được các lượt này xác nhận; thêm slot làm ITL cao hơn trong phép đo.

![Knee](../results/sweep.svg)

## Giới hạn

Qwen3-1.7B nhỏ hơn 8B của đề; không suy rộng các kết quả cho model 8B. Máy một GPU 4 GB, nhiệt độ và tải nền có thể thay đổi; Vulkan đã gặp lỗi NVIDIA `ErrorDeviceLost`, còn các số đo phục vụ trên CUDA. Các rate dùng 20 request: p95 nhạy với ngoại lệ, lại được tổng hợp từ nhiều lượt chạy riêng. `-np 2` có lần 17 timeout chưa xác định nguyên nhân; lần lặp cùng rate không gặp lỗi. Gate chỉ dùng 8 chunk văn bản tổng hợp và 30 task tiếng Việt; Q4 sát ranh 90% và đã trượt khi đo trên CPU. Không đo cửa 2 context dài; không khẳng định sẵn sàng cho triển khai thực tế.
