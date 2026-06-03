# TrafficSignProject

Ứng dụng web nhận diện biển báo giao thông bằng mô hình Deep Learning, được triển khai với Streamlit và TensorFlow.

## Tổng quan

TrafficSignProject là hệ thống nhận diện 43 loại biển báo giao thông phổ biến dựa trên ảnh đầu vào. Dự án bao gồm giao diện người dùng Streamlit và module xử lý, tiền xử lý ảnh, cùng mô hình đã huấn luyện sẵn.

## Tính năng chính

- Nhận diện biển báo giao thông từ ảnh tải lên.
- Hiển thị dự đoán Top 3 cùng biểu đồ xác suất.
- Tự động tiền xử lý ảnh đầu vào về định dạng phù hợp cho mô hình.
- Truy xuất kết quả dựa trên mô hình TensorFlow/Keras.

## Cấu trúc dự án

- `app/app.py` - Ứng dụng Streamlit chính.
- `src/inference.py` - Lớp `TrafficSignDetector` tải mô hình và thực hiện dự đoán.
- `src/preprocessor.py` - Hàm tiền xử lý ảnh trước khi chuyển vào mô hình.
- `models/final/traffic_sign_model.h5` - Mô hình huấn luyện sẵn.
- `assets/` - Tài nguyên giao diện như logo và hình ảnh minh họa.
- `data/` - Thư mục lưu trữ dữ liệu thô và dữ liệu đã xử lý.
- `requirements.txt` - Danh sách thư viện Python cần cài đặt.

## Yêu cầu hệ thống

- Python 3.8 hoặc mới hơn
- `pip`
- Thư viện Python:
  - `streamlit`
  - `tensorflow`
  - `Pillow`
  - `numpy`

## Hướng dẫn cài đặt

1. Mở terminal tại thư mục gốc `TrafficSignProject`.
2. Tạo và kích hoạt môi trường ảo:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

3. Cài đặt các phụ thuộc:

```bash
pip install streamlit
pip install -r requirements.txt
```

> Nếu `streamlit` đã được liệt kê trong `requirements.txt`, bạn chỉ cần chạy `pip install -r requirements.txt`.

## Chạy ứng dụng

Khởi chạy ứng dụng bằng lệnh sau:

```bash
streamlit run app/app.py
```

Sau khi thực thi, Streamlit sẽ mở một trang web nội bộ để bạn tải ảnh và xem kết quả.

## Cách sử dụng

1. Truy cập giao diện ứng dụng trong trình duyệt.
2. Tải ảnh biển báo vào khu vực upload.
3. Nhấn nút **"Kích Hoạt AI Nhận Diện"**.
4. Xem kết quả dự đoán và biểu đồ xác suất Top 3.

## Hoạt động của mô hình

- Ảnh đầu vào được chuyển về kích thước **64x64** pixel.
- Mô hình trả về xác suất cho 43 lớp biển báo.
- Nếu độ tin cậy dự đoán thấp hơn 50%, ứng dụng có thể cảnh báo rằng ảnh chưa được học hoặc không xác định.

## Lưu ý quan trọng

- Ứng dụng chỉ hoạt động chính xác với các loại biển báo được huấn luyện trong mô hình.
- Kết quả có thể không chính xác với ảnh bị mờ, góc chụp xấu hoặc dữ liệu ngoài phân phối.

## Mở rộng và phát triển

- Huấn luyện lại mô hình với dữ liệu mới hoặc dữ liệu mở rộng.
- Bổ sung chức năng nhận diện từ camera/webcam.
- Cải thiện giao diện người dùng và thông tin kết quả.

---

`TrafficSignProject` là giải pháp nhận diện biển báo giao thông bằng AI với giao diện Streamlit thân thiện và dễ sử dụng.
