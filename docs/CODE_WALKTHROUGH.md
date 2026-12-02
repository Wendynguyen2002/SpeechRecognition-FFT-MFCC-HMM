# Đọc source từ đầu: giải thích các bước theo pipeline

## 0. Dòng chạy chính

`run.py` tải Train/Test, kiểm tra người nói không trùng nhau, rồi gọi `run_bt1`, `run_bt2` hoặc `run_bt3` trong `speechlab/experiments.py`.

### Thuật ngữ

- **Sample**: một giá trị biên độ tín hiệu.
- **Sampling rate (16 kHz)**: mỗi giây âm thanh có 16.000 sample.
- **Frame**: 25 ms = 400 mẫu, dịch 10 ms = 160 mẫu mỗi lần.
- **STE**: năng lượng trung bình bình phương của một frame.
- **VAD**: phân biệt khoảng lặng và vùng chứa tiếng nói.
- **Stable region**: 1/3 ở giữa vùng nguyên âm sau VAD.
- **Feature vector**: tập các con số mô tả một frame/file.
- **Template**: vector đại diện cho một nguyên âm.
- **Euclidean**: khoảng cách Euclid giữa vector Test và vector mẫu.
- **Centroid**: tâm của một cụm K-means.
- **MFCC**: hệ số mô tả đường bao phổ sau Mel filter bank, log và DCT.
- **Delta/Delta²**: biến đổi bậc một và bậc hai theo thời gian của MFCC.
- **GMM**: hỗn hợp nhiều phân phối Gaussian ở trạng thái HMM.
- **HMM**: mô hình xác suất chuyển trạng thái và sinh chuỗi quan sát MFCC.
- **EM/Baum-Welch**: quá trình cập nhật tham số GMM-HMM từ dữ liệu.
- **Likelihood/Log-likelihood**: độ phù hợp của chuỗi tín hiệu với mô hình; lớn hơn là tốt hơn.
- **Speaker-independent**: người nói ở Test không trùng Train.

## 1. Tiền xử lý chung

`data.py:read_wav()` bảo đảm WAV mono, 16000 Hz và tín hiệu hữu hạn. `features.py:frame_signal()` chuyển dạng sóng thành dãy frame. `segment_speech()` tính STE và lấy nhóm frame vượt ngưỡng có độ dài lớn nhất. `stable_segment()` lấy đoạn 1/3 ở giữa. `normalized_frames()` áp cửa sổ Hamming.

Sau mỗi bước, mở `results/bt1/segmentation_example.png` để kiểm tra điểm đầu/cuối vùng tiếng nói và vùng ổn định màu xanh. Nếu phân đoạn sai thì toàn bộ ba bài đều có thể bị ảnh hưởng.

## 2. BT1

```
WAV → VAD → 1/3 giữa → M frame → M FFT vector
                                     ↓ mean frame
                            vector mỗi file nói
                                     ↓ mean người nói
                            5 template /a/e/i/o/u/
```

`features.py:fft_frames()` trả về số chiều N_FFT (512/1024/2048). `templates.py:average_templates()` tính trung bình hai cấp. `templates.py:predict_euclidean()` tính 5 khoảng cách từ Test đến 5 template và chọn **nhỏ nhất**.

## 3. BT2

Thay FFT bằng MFCC 13 chiều trong `features.py:mfcc_frames()`. Bản cơ bản vẫn dùng trung bình hai cấp. Bản nâng cao đưa **tất cả frame trong 1/3 giữa của mỗi lớp** vào 5 bài toán K-means riêng. Nếu K=5 thì có 25 centroid. Test lấy trung bình vector MFCC của file rồi tìm khoảng cách Euclid nhỏ nhất trong 25 centroid. Số cụm 2,3,4,5 không nên chọn tùy tiện mà báo cáo từng accuracy.

## 4. BT3

Không lấy trung bình toàn thời gian như BT1/BT2. Đầu vào mỗi mẫu là ma trận `T × D` với D=13/26/39. `hmm.py:GMMHMM` tạo nStates trạng thái HMM; tại mỗi trạng thái sử dụng nMixes phân phối Gaussian. Xác suất chuyển giới hạn ở trạng thái hiện tại hoặc trạng thái tiếp theo (left-to-right).

Trong EM, Forward-Backward tính xác suất trạng thái, sau đó cập nhật Gaussian mean/variance, mixture weight và transition. Mỗi WAV được tính riêng, **không** ghép chuỗi các file rồi cho HMM đi qua ranh giới giữa hai file. Tại Test, cùng một chuỗi MFCC được chấm điểm bởi 5 HMM; chọn **Log-likelihood cao nhất**.

### Lựa chọn mô hình BT3

`fold_indices()` chia Cross-Validation theo speaker, không trộn cùng người giữa Train và Validation. `run_bt3()` duyệt 27 cấu hình, tính Accuracy trung bình trên fold, chọn bộ cao nhất, rồi huấn luyện lại 5 HMM trên **toàn bộ Train**, mới sử dụng tập Test.

**Kiểm tra số dòng:** `results/bt3/grid_search.csv` phải có 27 dòng dữ liệu (không tính header) để tuyên bố đã thử đầy đủ 27 cấu hình. `quick_smoke_test` phải là `false`. Số vòng EM phải được ghi trong `best_config.json`.

## 5. Đọc kết quả

- `*_accuracy.csv`: so sánh từng cấu hình.
- `predictions.csv`: dự đoán đúng/sai theo từng file.
- `confusion_matrix.csv` và `.png`: hàng là nhãn thật, cột là nhãn dự đoán.
- `em_convergence.png`: tổng log-likelihood Train của từng mô hình nguyên âm qua vòng lặp EM.
- `run.log`: kiểm tra lỗi, số lượng train/test, cấu hình và Accuracy.

Lưu ý kết quả tốt nhất của BT1/BT2 được **chọn từ Test** theo yêu cầu đề nên số điểm Test này có thiên lệch lựa chọn; không dùng để chứng minh một cách tuyệt đối rằng MFCC luôn tốt hơn FFT trong mọi dataset.
