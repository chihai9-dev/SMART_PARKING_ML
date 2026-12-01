# SmartParking — Nhận diện biển số xe (ALPR)

SmartParking là ứng dụng nhận diện ký tự biển số xe Việt Nam từ ảnh hoặc webcam.

## Chức năng chính

- Nhận diện từ ảnh tải lên hoặc webcam.
- Tìm vùng biển số, đọc và chuẩn hóa ký tự, kiểm tra định dạng biển số Việt Nam thông dụng.
- Tách từng ký tự trên vùng biển số, nhận dạng bằng HOG + SVM-RBF và ghép lại theo đúng thứ tự đọc.
- Lưu và tra cứu lịch sử lượt nhận diện, ảnh biển số đã cắt và màu dự đoán trong SQL Server.
- Xem thống kê, xuất nhật ký CSV và kiểm tra API qua Swagger.

## Công nghệ

| Thành phần | Công nghệ | Nhiệm vụ |
|---|---|---|
| Giao diện | React 19, TypeScript, Vite, Tailwind CSS | Tải ảnh, webcam, kết quả, thống kê và nhật ký |
| Dịch vụ AI | Python, Flask, OpenCV, ONNX Runtime | Nhận ảnh, phát hiện biển số, tách và nhận dạng ký tự |
| Phát hiện biển số | YOLOv8 ONNX (`models/vision/best.onnx`) | Đề xuất vùng biển số; bộ dò contour/heuristic là phương án dự phòng |
| Nhận dạng ký tự | HOG 324 chiều + SVM-RBF | Nhận dạng từng ảnh ký tự rồi ghép thành biển số |
| API nghiệp vụ | ASP.NET Core 10, Dapper, Swagger | Quản lý và truy vấn lượt nhận diện |
| Cơ sở dữ liệu | Microsoft SQL Server | Lưu bảng `PlateScans` |

## Kiến trúc và luồng hoạt động

```text
Trình duyệt (React)
  ├─ Ảnh tải lên hoặc khung hình webcam
  ▼
Vite proxy ──► Python Flask AI (cổng 5000)
                 1. Kiểm tra ảnh (tối đa 8 MB), giải mã bằng OpenCV
                 2. YOLOv8 tìm biển; dùng bộ dò dự phòng nếu cần
                 3. Tách từng ký tự → HOG → SVM-RBF
                 4. Sắp xếp ký tự theo dòng/cột → ghép và kiểm tra biển số
                 5. Trả ký tự, độ tin cậy, ảnh cắt/đánh dấu, màu và so sánh
                         │
                         └─ Kết quả hợp lệ ─► .NET Web API (cổng 5049)
                                                │ Dapper
                                                ▼
                                         SQL Server / PlateScans
```

### Chi tiết xử lý ảnh

1. **Nhận ảnh:** React gửi ảnh tải lên hoặc khung hình webcam dưới dạng multipart đến Flask thông qua Vite proxy. Webcam gửi các khung hình để xem trước; khi cùng biển số ổn định qua ba khung hình liên tiếp, giao diện gửi lượt quét để lưu.
2. **Kiểm tra và giải mã:** Flask yêu cầu ảnh hợp lệ, giới hạn kích thước tải lên 8 MB, sau đó giải mã thành ảnh BGR bằng OpenCV.
3. **Phát hiện biển:** Bộ nhận diện ưu tiên YOLOv8 ONNX. Nếu mô hình không sẵn sàng hoặc không tìm thấy vùng phù hợp, hệ thống sử dụng các phương pháp contour/heuristic.
4. **Tách ký tự:** Vùng biển được tách thành từng ký tự bằng YOLO ký tự nếu có model, hoặc bộ phân đoạn OpenCV dự phòng.
5. **Nhận dạng và ghép:** Mỗi ảnh ký tự được chuẩn hóa, trích HOG 324 chiều và phân loại bằng SVM-RBF. Ký tự được sắp xếp theo dòng trên/dưới, trái/phải, áp dụng luật định dạng biển số Việt Nam rồi ghép thành chuỗi hoàn chỉnh.
6. **Hiển thị và lưu:** Flask trả chuỗi biển số, từng ảnh ký tự, độ tin cậy và ảnh đánh dấu. Khi lưu lượt quét, dịch vụ AI gọi .NET API; API dùng Dapper ghi vào `PlateScans`.

## Dữ liệu và mô hình nhận dạng ký tự

Dataset huấn luyện gồm các crop ký tự được sắp theo lớp trong `data/char_dataset/`. Mỗi crop được chuẩn hóa về `32×32`, trích HOG 324 chiều và đưa vào SVM-RBF. Các ảnh tổng hợp chỉ dùng để bổ sung tập train nếu cần; không được xem là bằng chứng hiệu năng camera thực.

Huấn luyện mô hình nhận dạng ký tự từ thư mục gốc:

```powershell
python train_char_classifier.py
```

Script trích xuất HOG và huấn luyện SVM-RBF cho 31 lớp ký tự Việt Nam, sau đó lưu model/metadata trong `models/classification/` và kết quả trong `outputs/results/`. Dữ liệu giả lập nếu được dùng thì chỉ bổ sung cho huấn luyện, không được xem là bằng chứng hiệu năng ảnh camera thực. Khi có ảnh thật được giữ riêng, báo cáo đánh giá trên ảnh thật; nếu chỉ có dữ liệu tổng hợp, báo cáo ghi rõ điều đó.

Các báo cáo gồm Accuracy, Precision/Recall/Macro-F1, ma trận nhầm lẫn và độ trễ nhận dạng từng ký tự. Độ trễ chỉ đo bước phân loại ký tự, không bao gồm phát hiện biển, phân đoạn hoặc trích xuất HOG, vì vậy không phải thời gian xử lý toàn ảnh.

Kết quả so sánh ký tự hiện có trong `outputs/results/char_algorithm_comparison.json` và model chính trong `models/classification/char_svm_weights.npz`. Đây là kết quả trên dataset hiện tại, không bảo đảm hiệu năng với camera hoặc phiên chụp độc lập khác. Huấn luyện lại khi dịch vụ Python đang chạy thì cần khởi động lại dịch vụ để nạp model mới.

## Yêu cầu

- Windows 10/11 (các lệnh bên dưới dùng PowerShell).
- Python 3.10 trở lên, pip.
- Node.js 20.19+ (hoặc 22.12+) và npm.
- .NET 10 SDK.
- Microsoft SQL Server (LocalDB, Express hoặc máy chủ SQL có thể truy cập) và SQL Server Management Studio (SSMS) để khởi tạo database thuận tiện.

## Cài đặt lần đầu

Thực hiện tại thư mục gốc repository.

### 1. Cài thư viện Python

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể chạy lệnh này trong cửa sổ PowerShell hiện tại rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2. Cài Frontend

```powershell
cd frontend
npm install
cd ..
```

### 3. Tạo database

Trong SSMS, kết nối đến SQL Server của bạn, mở và chạy `database/init_smartparking_sqlserver.sql`. Script tạo database `SmartParking`, bảng `dbo.PlateScans` và các cột màu cần thiết.

Backend mặc định kết nối `localhost\SQLEXPRESS` bằng Windows Authentication. Nếu cấu hình SQL Server của bạn khác, sửa connection string `DefaultConnection` trong `Backend/src/Smartparking.Api/appsettings.json`, hoặc ghi đè bằng biến môi trường .NET `ConnectionStrings__DefaultConnection`. Không đưa mật khẩu hoặc thông tin nhạy cảm vào Git.

Với database cũ chưa có cột màu, chạy `database/migrations/20261118_add_plate_color.sql`. Chỉ với database cũ có cột không còn dùng `VehicleType`, có thể chạy thêm `database/migrations/20261117_remove_vehicle_type.sql`. Không cần chạy migration này cho database mới.

### 4. Cấu hình Backend (nếu cần)

Python mặc định gọi Backend tại `http://127.0.0.1:5049`. Muốn dùng địa chỉ khác, đặt biến môi trường `SMARTPARKING_API_URL` trước khi chạy Python service, ví dụ:

```powershell
$env:SMARTPARKING_API_URL = "http://127.0.0.1:5049"
```

## Chạy ứng dụng

Mở **ba cửa sổ PowerShell** tại thư mục gốc repository và để cả ba dịch vụ chạy.

**Cửa sổ 1 — Python AI Service**

```powershell
.\venv\Scripts\Activate.ps1
python app\app.py
```

AI API mặc định chạy tại `http://127.0.0.1:5000`.

**Cửa sổ 2 — .NET Backend**

```powershell
dotnet run --project Backend\src\Smartparking.Api
```

Backend HTTP chạy tại `http://localhost:5049`; Swagger UI tại `http://localhost:5049/swagger`.
Trong Swagger UI, chọn **SmartParking Python AI Service** ở danh sách tài liệu để thử các endpoint Flask. Python service phải đang chạy ở cổng 5000. Swagger tải tài liệu và chuyển tiếp request Python qua Backend cùng origin, nên cũng hoạt động khi mở Swagger qua HTTPS mà không bị trình duyệt chặn mixed content/CORS.

**Cửa sổ 3 — Frontend**

```powershell
cd frontend
npm run dev
```

Mở địa chỉ Vite được in ra trong terminal, thường là `http://localhost:5173`. Trong giao diện, chọn **Tải ảnh nhận diện** để tải ảnh JPG/PNG/WEBP, hoặc chọn **Quét camera** và cấp quyền webcam. Kết quả lịch sử xuất hiện khi SQL Server và .NET Backend đã kết nối.

## API tham khảo

| Dịch vụ | Endpoint | Mô tả |
|---|---|---|
| Python | `POST /api/preview-plate` | Nhận diện thử khung hình webcam, không lưu lượt quét |
| Python | `POST /api/scan-plate` | Nhận diện từng ký tự, ghép biển số và thử gửi lượt quét tới Backend |
| Python | `GET /api/model-info` | Xem metadata mô hình nhận dạng ký tự |
| Python | `GET /api/scans` | Lấy lịch sử scan tạm trong bộ nhớ của dịch vụ |
| Python | `GET /scan-image/{filename}` | Phục vụ ảnh scan đã lưu |
| .NET | `GET /api/PlateScans?search=...` | Lấy/tìm kiếm lịch sử |
| .NET | `GET /api/PlateScans/stats` | Lấy thống kê |
| .NET | `GET /api/PlateScans/{id}` | Lấy một lượt quét |
| .NET | `POST /api/PlateScans` | Tạo lượt quét |
| .NET | `DELETE /api/PlateScans/{id}` | Xóa lượt quét |

Frontend dùng Vite proxy: `/python-api/*` chuyển tới Flask và `/backend-api/*` chuyển tới .NET. Có thể gọi trực tiếp các URL trên cổng 5000 và 5049 khi kiểm thử dịch vụ riêng.
Flask cung cấp OpenAPI tại `http://localhost:5000/openapi.json`; Backend chuyển tài liệu này qua `/python-api/openapi.json` và chuyển tiếp các lệnh **Try it out** tới Flask. Khi chạy bằng Docker Compose, địa chỉ nội bộ Python được cấu hình là `http://python-api:5000`; khi chạy PowerShell trên máy Windows, Backend mặc định dùng `http://127.0.0.1:5000`.

## Kiểm thử và kiểm tra chất lượng

Từ thư mục gốc:

```powershell
python -m pytest
```

Build và lint giao diện:

```powershell
cd frontend
npm run build
npm run lint
```

Build Backend:

```powershell
dotnet build Backend\SmartParking.slnx
```

Để kiểm tra thủ công toàn hệ thống: khởi chạy đủ ba dịch vụ, tải một ảnh biển số rõ nét, kiểm tra ký tự/màu/ảnh crop, rồi mở nhật ký và xác nhận bản ghi trong SQL Server. Thử riêng webcam, ảnh không hợp lệ và tình huống Backend/database chưa chạy.

## Giới hạn và xử lý sự cố

- Kết quả phụ thuộc chất lượng ảnh, góc chụp, ánh sáng, độ phân giải và khả năng mô hình phát hiện/OCR; luôn xác nhận biển số trước khi dùng nghiệp vụ.
- Độ chính xác phụ thuộc chất lượng ảnh, khả năng tách ký tự, góc chụp và ánh sáng.
- Frontend, Flask, Backend và SQL Server đều cần chạy để có đầy đủ trải nghiệm; nếu chỉ chạy Flask, kết quả nhận diện có thể có nhưng nhật ký database không cập nhật.
- Nếu không lưu được, kiểm tra SQL Server đang chạy, database/bảng đã khởi tạo và connection string; Swagger giúp kiểm tra riêng kết nối Backend.
- Nếu không có webcam hoặc trình duyệt không cấp quyền camera, vẫn có thể kiểm thử qua tải ảnh.

## Tài liệu khác

- [`docs/ML_LIFECYCLE.md`](docs/ML_LIFECYCLE.md): tổ chức dữ liệu, huấn luyện/đánh giá và vòng đời mô hình.
- [`data/labeled_plates/README.md`](data/labeled_plates/README.md): nguồn ảnh, nhãn và ghi công dataset.
