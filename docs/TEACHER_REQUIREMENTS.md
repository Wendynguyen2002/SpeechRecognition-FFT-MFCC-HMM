# Checklist đối chiếu yêu cầu của giảng viên (BT1–BT3)

Nguồn: `K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx` (tài liệu giao bài chính thức). Nội dung dưới đây là checklist cài đặt, **không phải số liệu dự đoán**.

| Yêu cầu | Thực hiện | File |
|---|---|---|
| Train/Test riêng theo người nói | Có; kiểm tra speaker ID trùng | `speechlab/data.py` |
| Phân đoạn tiếng nói/khoảng lặng | STE và ngưỡng năng lượng động | `speechlab/features.py` |
| Lấy 1/3 giữa vùng nguyên âm ổn định | Có cho BT1 và BT2 | `stable_segment` |
| BT1: FFT 512,1024,2048 | Có đủ 3 cấu hình | `fft_frames`, `run_bt1` |
| Trung bình frame → trung bình người nói | Có; mỗi file/trường hợp có trọng số bằng nhau | `average_templates` |
| So khớp Euclidean với 5 nguyên âm | Có | `predict_euclidean` |
| 5 vector FFT/MFCC cùng hình | Có | `fft_templates.png`, `mfcc_templates.png` |
| BT2: MFCC 13 chiều | Có | `mfcc_frames` |
| BT2: K-means 2,3,4,5 trên tất cả frame từng lớp | Có | `kmeans_templates` |
| BT2: tự viết so khớp 5×K khoảng cách | Có | `predict_euclidean` |
| BT3: 13/26/39 MFCC (Delta/Delta2) | Có | `mfcc_frames`, `delta` |
| BT3: States 3,4,5; Mixes 1,2,3 | Có, grid 27 bộ | `run_bt3` |
| BT3: Validation/CV trước Test | Có, StratifiedGroupKFold theo speaker | `fold_indices` |
| BT3: EM, log-likelihood theo vòng lặp | Có | `GMMHMM.history`, `em_convergence.png` |
| BT3: Train lại toàn bộ Train sau chọn cấu hình | Có | `run_bt3` |
| Từng file Test, dự đoán, đúng/sai | Có | `predictions.csv` |
| Accuracy và confusion matrix 5x5 | Có | `*_accuracy.csv`, `confusion_matrix.png` |

## Những thông số nhóm tự chọn

- 25 ms frame, hop 10 ms, cửa sổ Hamming.
- STE với ngưỡng tương đối 0,12 và khử khoảng ngắt ngắn.
- MFCC C0..C12, 26 Mel triangles (HTK scale), DCT loại II, power spectrum và FFT 512.
- BT3 lưu nguyên vẹn trình tự vùng nguyên âm sau VAD để học HMM; không chỉ lấy 1/3 giữa như BT1/BT2.
- HMM dạng Left-to-Right với covariance diagonal, covariance floor 1e-3.
- Hạt giống số ngẫu nhiên 42; 4-fold theo người nói.

## Sai khác cần thầy xác nhận

1. ZIP gốc: Train **28 người / 140 file**, Test **14 người / 70 file**, đề ghi 21 người/105 file cho mỗi tập.
2. BT3 kế thừa BT2 nhưng muốn học chuỗi HMM: nhóm giữ toàn bộ nguyên âm sau VAD; nếu giảng viên bắt buộc chỉ lấy 1/3 giữa thì phải sửa `whole_word` cho BT3 và chạy lại.
3. BT1 sử dụng FFT đầy đủ N_FFT chiều; phổ một phía chỉ có N_FFT/2+1 chiều.
4. MFCC tính bằng hàm SciPy và Mel filter bank cài đặt tại project, không dùng default của Librosa; nếu yêu cầu sử dụng bắt buộc Librosa, cần thay backend và chạy lại thực nghiệm.

## Báo cáo

- Giải thích **từng bước cài đặt, sơ đồ luồng, hình minh chứng, và số liệu**; phần lý thuyết chỉ nên cô đọng ở quyển báo cáo, không kéo dài trong slide.
- Thầy yêu cầu quyển PDF tối đa 20 trang, source GitHub, và slide PDF.
- Tải dataset âm thanh từ nơi giảng viên cung cấp; không đẩy lên GitHub nếu chưa có quyền.
