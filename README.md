# Image Processing Lab

Demo desktop cho môn **Xử lý ảnh**, viết bằng Python, OpenCV, NumPy và PySide6.
Chọn ảnh, kéo chuột để chọn vùng xử lý, thay đổi tham số và so sánh ảnh gốc với kết quả.
Ứng dụng chạy cục bộ, không cần model AI, server hoặc Internet sau khi cài thư viện.

![Giao diện demo xử lý ảnh với ảnh mẫu hình học](assets/demo.png)

## Chức năng

- Cắt vùng ảnh bằng chuột (ROI).
- Resize giữ tỉ lệ và thêm nền thành khung vuông.
- Xoay và phóng/thu ảnh bằng biến đổi affine.
- Làm mờ Gaussian, mosaic và làm mờ với mask chuyển mềm.
- Chuyển ảnh xám và phân ngưỡng nhị phân.
- Co/giãn vùng trắng: erosion và dilation.
- Phép mở/đóng: opening và closing.
- Phát hiện biên Canny.
- Lưu ảnh kết quả hoặc ảnh đối chiếu trước/sau.

## Cài đặt và chạy

Yêu cầu **Python 3.10 trở lên**. Đã kiểm tra trên Windows với Python 3.12.

```powershell
git clone https://github.com/dinhtung2722005/image_processing.git
cd image_processing
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Sau khi đã cài thư viện, trên Windows có thể chạy lại bằng:

```powershell
.\run-demo.ps1
```

Trên macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

## Sử dụng

1. Chọn **Mở ảnh…** hoặc dùng **Ảnh mẫu** được tạo sẵn tại máy.
2. Chọn phép xử lý ở cột trái và thay đổi tham số.
3. Với cắt ảnh, Gaussian, mosaic và mask chuyển mềm: kéo chuột trên ảnh gốc để chọn ROI. Khi chưa chọn, dùng toàn ảnh.
4. Các phép còn lại áp dụng trên toàn ảnh gốc.
5. Chọn **Lưu kết quả…** hoặc **Lưu đối chiếu…** để xuất ảnh.

Mỗi phép xử lý bắt đầu từ ảnh gốc; các phép không cộng dồn. Kernel chẵn được làm tròn lên số lẻ kế tiếp. Thời gian hiển thị chỉ đo bước xử lý ảnh, không bao gồm đọc/ghi hoặc vẽ giao diện.

Phím tắt: **Ctrl+O** mở ảnh, **Ctrl+S** lưu kết quả.

## Cấu trúc

| File | Nội dung |
|---|---|
| `processing.py` | Các thuật toán xử lý ảnh, đọc/ghi ảnh và tạo ảnh mẫu |
| `app.py` | Giao diện, kéo chọn ROI, điều chỉnh tham số và lưu kết quả |
| `test_processing.py` | 11 kiểm tra thuật toán và đọc/ghi ảnh |
| `requirements.txt` | Các thư viện cần cài |
| `run-demo.ps1` | Lệnh khởi động trên Windows |
| [HUONG_DAN.txt](HUONG_DAN.txt) | Giải thích nguồn thuật toán và kịch bản thuyết trình khoảng 5 phút |

Ảnh xuất được lưu vào `outputs/` theo mặc định; thư mục này được bỏ qua bởi Git.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_processing.py
```

Các kiểm tra bao gồm bảo toàn ảnh gốc, tọa độ crop, giữ tỉ lệ resize, tính chất erosion/dilation, loại nhiễu/lấp lỗ bằng opening/closing, kiểm tra tham số Canny và đọc/ghi ảnh có đường dẫn tiếng Việt.

## Nguồn thuật toán

Demo tách và đơn giản hóa một số phép xử lý ảnh từ [repo processing-image](https://github.com/dinhtung2722005/processing-image), dựa trên mã InsightFace:

- `utils/face_align.py`: resize giữ tỉ lệ, đệm nền và biến đổi affine.
- `app/privateframe/artifact_render.py`: Gaussian và mosaic.
- `model_zoo/inswapper.py`: erosion/dilation, làm mềm mask và alpha blending.

Các đường dẫn trên tính từ `python-package/insightface/` của repo nguồn. InsightFace có các tác giả/cộng tác viên gồm Jia Guo; README của repo nguồn công bố mã theo giấy phép MIT.

Chuyển xám, phân ngưỡng, Canny, opening và closing được triển khai hoặc kết hợp thêm để phục vụ môn học. Demo không phải bản sao nguyên vẹn các hàm nguồn và không kèm model pretrained.
