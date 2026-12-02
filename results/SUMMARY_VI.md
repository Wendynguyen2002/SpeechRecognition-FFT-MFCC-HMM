# Kết quả thực nghiệm thực tế (dataset giảng viên cung cấp)

Chỉ ghi kết quả lấy từ CSV thực sự được chạy, không nội suy. Split Train=140/28 người, Test=70/14 người.

## BT1 — FFT + Euclidean

| N_FFT | Đúng / 70 | Accuracy |
|---:|---:|---:|
| 512 | 57 | 81.43% |
| 1024 | 56 | 80.00% |
| 2048 | 56 | 80.00% |

**Ma trận nhầm lẫn cấu hình tốt nhất:** Tốt nhất: /a/ (13/14); sai nhiều nhất: /u/ (4 lỗi).

## BT2 — MFCC + K-means

| K | Số vector mẫu | Đúng / 70 | Accuracy |
|---:|---:|---:|---:|
| 1 | 5 | 54 | 77.14% |
| 2 | 10 | 60 | 85.71% |
| 3 | 15 | 56 | 80.00% |
| 4 | 20 | 62 | 88.57% |
| 5 | 25 | 63 | 90.00% |

**Ma trận nhầm lẫn cấu hình tốt nhất:** Tốt nhất: /u/ (14/14); sai nhiều nhất: /e/ (3 lỗi).

## BT3 — MFCC + GMM-HMM

- Số cấu hình được đánh giá: **27/27**.
- Số fold theo speaker: **4**.
- Số vòng EM tối đa trong chạy này: **4**.
- Cấu hình được chọn theo Validation: **MFCC=13, nStates=5, nMixes=1**.
- Accuracy CV: **90.00%**.
- Accuracy Test sau re-train: **90.00%**.
- Smoke test (không phải grid đủ 27): **False**.

**Nhận xét:** Tốt nhất: /u/ (14/14); sai nhiều nhất: /a/ (3 lỗi).

## Ghi chú phương pháp

- BT1/BT2 chọn cấu hình tốt nhất theo Test đúng yêu cầu đề; điểm được chọn có thiên lệch chọn mô hình.
- BT3 chọn cấu hình theo Cross-Validation với người nói không trùng fold; Test chỉ dùng sau re-train.
- Việc sử dụng tối đa 4 vòng EM để sàng lọc ban đầu không được đánh đồng với thí nghiệm mặc định 15 vòng.
- Dữ liệu 28/14 người khác đề văn bản 21/21; cần giảng viên xác nhận.
