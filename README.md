# idscalib-lab

Mô phỏng chính xác quy mô nhỏ cơ chế **IDS tự hiệu chuẩn ngưỡng trên chính
các non-alert của nó**: buffer chỉ nhận điểm không báo động, ngưỡng quantile
tính lại từ buffer đó, và xác suất báo động trên mẫu âm tiếp theo phình lên
dù phân phối điểm âm không hề thay đổi.

Nguồn cảm hứng: Kachna, Chaib & Dhelim, *When a Network Intrusion Detector
Calibrates Its Threshold on Its Own Non-Alerts*, arXiv:2612.33675 (nộp
20/12/2026). Chỉ đọc abstract; mô hình dưới đây là **tái dựng tường minh**
khớp cả hai con số định lượng trong abstract, không tuyên bố tái lập toàn
văn hay thí nghiệm UGR'16 của tác giả.

## Mô hình tái dựng

Điểm âm qua biến đổi CDF quần thể thành `U ~ Uniform(0,1)`; ngưỡng là
quantile quần thể `T`, ngưỡng đầu `T0 = 1 - alpha` (FPR danh nghĩa
`alpha`). Chỉ non-alert (`U <= T` hiện hành) được nhận vào buffer. Cập nhật
bắt đầu sau `start` lượt nhận; với `n` điểm đã nhận, ngưỡng là phần tử nhỏ
thứ `r_n` của buffer theo lịch rank

```
r_n = ceil((1 - alpha)(n + 1)),   a_n = n - r_n   (allowance)
```

**Bất biến pool dưới ngưỡng:** có điều kiện theo ngưỡng hiện hành `T`, các
phần tử buffer nằm dưới `T` là i.i.d. `Uniform(0, T)`. Đúng ở lần cập nhật
đầu (thống kê thứ tự của mẫu i.i.d. `Uniform(0, T0)`), giữ nguyên qua các
lượt nhận trung gian, và giữ nguyên tại mỗi lần allowance `a_n` tăng: ngưỡng
mới là max của pool dưới ngưỡng cộng lượt nhận kích hoạt — `B` ứng viên
i.i.d. `Uniform(0, T)` — nên chính xác

```
E[T' | T] = T * B/(B+1),   E[T'^k | T] = T^k * B/(B+k),
E[1/T' | T] = (1/T) * B/(B-1).
```

Giữa hai lần allowance tăng, ngưỡng không đổi. Hai quy ước thời điểm:
`lag=0` áp dụng allowance tăng ngay lượt kích hoạt (`B = r_n`); `lag=1` áp
dụng trễ một lượt nhận, pool có thêm một ứng viên (`B = r_n + 1`). Mọi số
liệu chính xác dùng `fractions.Fraction`, thư viện chuẩn thuần.

## Phát hiện chính (alpha = 2%, buffer m = 720)

- **Khớp abstract ở cả hai mốc:** bắt đầu cập nhật ở lượt 720 cho xác suất
  báo động kỳ vọng **3,9029%** (cận dưới sắc của abstract); bắt đầu ở lượt
  120 với quy ước `lag=1` cho **6,9854%** (số dạng đóng của abstract). Quy
  ước tức thời `lag=0` cho 6,9979% — con số abstract phân biệt được quy ước
  trễ một lượt.
- **Ngưỡng chỉ rơi tại 12 thời điểm allowance tăng** (lượt nhận
  149, 199, …, 699; cỡ pool `B = 148, 197, …, 687`), còn lại đứng yên —
  cơ chế phình FPR là rời rạc theo bậc allowance, không trượt liên tục.
  Ngưỡng không bao giờ tăng trên mọi đường admissible (vét cạn lưới rời rạc
  trong test, 0 vi phạm).
- **Bắt đầu càng sớm càng tệ, phi tuyến:** start 400 → 4,9927%; 200 →
  6,2042%; 120 → 6,9854%; 49 → 8,2406%; start=1 → **53,1840%**. Alert vượt
  2× danh nghĩa khi start ≤ 683 và vượt 3× khi start ≤ 224 — chờ gần đầy
  buffer mới cập nhật vẫn không cứu được mốc 2×.
- **Độ phân tán và chi phí dòng:** độ lệch chuẩn xác suất báo động
  1,5314 điểm phần trăm; kỳ vọng số mẫu dòng cho một lượt nhận
  `E[1/T] = 1,075395` so với 1,020408 của ngưỡng cố định (+5,4% thời gian
  dòng để lấp buffer, vì báo động nhiều hơn thì nhận chậm hơn).
- **Đuôi phân phối khi cập nhật muộn nhất:** dù kỳ vọng chỉ 3,9029%,
  `P(xác suất báo động > 4%) = 39,13%` và `P(> 5%) = 2,556%` (Beta chính
  xác qua đồng nhất thức nhị thức); `P(> 6,9854%) ≈ 4,3e-6`.
- **Phòng thủ so sánh chính xác:** ngưỡng cố định 2,0000%; nhận mọi điểm
  (không chọn lọc) 1,9417% (`14/721`); chọn lọc start=720 là 3,9029%;
  chọn lọc start=120 là 6,9854%. Chọn lọc non-alert là thành phần duy nhất
  gây phình — bỏ chọn lọc thì quantile buffer vô hại.
- **Hệ số phình gần như không phụ thuộc alpha:** start=120, m=720 cho hệ số
  3,378× (alpha=1%), 3,493× (2%), 3,500× (5%), 3,323× (10%).
- **Buffer lớn hơn không cứu được, còn tệ hơn theo log:** cố định start=120,
  alert kỳ vọng 3,6198% (m=120) → 6,9854% (720) → 8,2571% (1440) →
  10,8386% (5760) → 12,0868% (11520); mỗi lần gấp đôi m cộng khoảng
  1,25 điểm phần trăm ở vùng lớn (số mũ suy giảm `alpha/(1-alpha)`).
- **Chu kỳ FIFO sau khi đầy tiếp tục phình** (Monte Carlo, seed cố định,
  800 trial): đầy buffer 6,9133% ± 0,0532; thêm 720 lượt nhận FIFO
  10,6764% ± 0,0564; thêm 2160 lượt 17,4835% ± 0,0639. Đây là số mô phỏng,
  không phải dạng đóng.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 21 test
python3 benchmarks/benchmark.py            # 9 bảng số
```

## Giới hạn

Chỉ abstract được đọc; lịch rank và quy ước `lag=1` là tái dựng khớp hai số
3,9029%/6,9854% của abstract chứ không đối chiếu toàn văn. Điểm âm i.i.d.
liên tục, số học chính xác, không drift phân phối, không điểm dương lọt vào
buffer; chu kỳ FIFO sau khi đầy chỉ có Monte Carlo. Số UGR'16 của abstract
(1,962% nhận mọi điểm so với 47,226% chỉ nhận non-alert trên Isolation
Forest) không được tái lập ở đây.

## English summary

Exact small-scale simulation of an intrusion detector that recalibrates its
quantile threshold only on its own non-alerts (reconstruction from the
abstract of arXiv:2612.33675). In population-quantile space the
below-threshold buffer pool is i.i.d. Uniform(0, T) conditional on the
threshold T, so each allowance increment of the rank schedule
r_n = ceil((1-alpha)(n+1)) multiplies E[T] by exactly B/(B+1) for a pool of
B candidates. At alpha = 2%, buffer 720: updating from admission 720 gives
3.9029% expected alert probability and updating from admission 120 (one-
admission lag convention) gives 6.9854%, matching both abstract numbers.
Earlier starts are sharply worse (start=1: 53.18%), the inflation factor is
roughly alpha-independent (~3.5x), larger buffers inflate more (log-scale),
and admitting all scores (1.9417%) or fixing the threshold (2%) removes the
effect entirely. Standard library only; exact Fraction arithmetic.
