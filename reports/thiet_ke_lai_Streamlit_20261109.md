# Thiết kế lại demo Streamlit M5 — 09/11/2026

**Kết luận: PASS.** Giao diện đã được triển khai trực tiếp tại `E:\fake-account-detection`, sử dụng môi trường `.venv` sẵn có. Dự đoán tiếp tục qua `src/inference.py` và PipelineModel RF_B của phiên M4 `20261109_111834_1dc92972`.

## Những file thay đổi trong lần thiết kế này

| File | Trạng thái | Nội dung |
|---|---|---|
| `app/app.py` | Sửa | Bốn trang tiếng Việt; nhập CSV/nhập tay; phân tích, lọc và tải kết quả; trạng thái tải mô hình; quản lý kết quả phiên |
| `app/dashboard.css` | Tạo mới | Nền xanh đen, cyan/tím, card, nút gradient, trạng thái thật/giả; CSS chỉ nhắm các key do ứng dụng sở hữu |
| `app/official_results.py` | Tạo mới | Đọc và đối chiếu metric, tham số, confusion matrix và checksum artifact chính thức; không gọi train hoặc đánh giá lại Test |
| `app/__init__.py` | Tạo mới | Khai báo package giao diện |
| `.streamlit/config.toml` | Tạo mới | Dark theme, màu biểu đồ, font hệ thống, bo góc, tắt thống kê sử dụng |
| `scripts/test_m5_demo.py` | Sửa | Bổ sung điều hướng tới trang dự đoán trước các kiểm thử giao diện cũ; giữ toàn bộ kiểm tra nghiệp vụ |
| `scripts/test_dashboard_ui.py` | Tạo mới | Kiểm thử bốn trang, số liệu chính thức, suy luận thực, bộ lọc/download và xóa kết quả cũ giữa các chế độ |
| `reports/thiet_ke_lai_Streamlit_20261109.md` | Tạo mới | Báo cáo này và danh sách bổ sung để rà soát commit |

Danh sách trên là phần bổ sung của đợt thiết kế giao diện, không thay thế danh sách bàn giao code M5 trước đó. Không stage, commit hoặc push Git; nhánh hiện tại vẫn là `tv2/m4-preparation`.

## Giao diện đã hoàn thành

- **Tổng quan:** tiêu đề hệ thống; bốn KPI 10.197 tài khoản, 20 đặc trưng, Test Accuracy 99,22%, Test F1_fake 99,56%; giới thiệu RF_B; quy trình dữ liệu; sáu kết quả CV và confusion matrix thực.
- **Dự đoán tài khoản:** tab Upload CSV và Nhập thủ công; tải CSV chỉ có header 20 đặc trưng; form hồ sơ/người theo dõi/hành vi tweet; chú thích đặc trưng; xử lý thiếu bằng Imputer đã học. `std_tweet_len_missing` được tính đúng khi nhập tay và được kiểm tra khi tải CSV.
- **Phân tích kết quả:** thẻ kết quả một tài khoản với màu thật/giả; điểm hai lớp; tổng số, số thật/giả; biểu đồ phân bố; lọc nhãn, tìm ID; bảng và CSV tải xuống dùng cùng tập con đã lọc.
- **Thông tin mô hình:** 50 cây, maxDepth 10; Train/Test 8.157/2.040; seed 42; CV 3-fold; bảng và biểu đồ sáu thí nghiệm; giải thích metric; nguồn artifact.
- Sidebar phân biệt rõ **artifact sẵn sàng nhưng chưa tải vào Spark** với **mô hình đã tải**. Mở trang thông tin không tự khởi động Spark.
- Mọi lần gửi đầu vào mới đều xóa kết quả cũ trước khi kiểm tra. Lỗi CSV hoặc nhập tay không để kết quả lần trước tồn tại ở chế độ khác hay trang phân tích.
- Điểm lớp giả được ghi rõ là đầu ra Random Forest chưa hiệu chỉnh xác suất. Ứng dụng nhận đặc trưng đã xử lý; không cung cấp dự đoán trực tiếp từ URL mạng xã hội.

## Nguồn số liệu chính thức

Ứng dụng đọc `results/M4/20261109_111834_1dc92972/results.csv`, JSON của các thí nghiệm, hồ sơ lựa chọn mô hình, split manifest và metadata mô hình đã khóa. Helper kiểm tra manifest và checksum trước khi hiển thị; cache được vô hiệu hóa khi dấu thời gian/kích thước nguồn thay đổi.

| Chỉ số RF_B trên Test đã khóa | Giá trị |
|---|---:|
| Accuracy | 0.992156862745 |
| Precision_fake | 0.996155958265 |
| Recall_fake | 0.995063082830 |
| F1_fake | 0.995609220637 |
| ROC-AUC | 0.998614730871 |
| CV F1_fake trên Train | 0.992777329030 |

Confusion matrix có hàng là nhãn thật, cột là nhãn dự đoán, thứ tự `[0, 1]`: `[[210, 7], [9, 1814]]`. RF_B được chọn bằng CV trên Train trước khi mở Test; giao diện chỉ trình bày kết quả đã có.

## Sao lưu trước khi sửa

Thư mục sao lưu nằm trong `results/`, được `.gitignore` bảo vệ:

```text
results/UI_redesign/20261109_162526_2c3bfed9_deployment/
  before/app/app.py
  before/scripts/test_m5_demo.py
  before_manifest.json
  revisions/
  final_verification.json
  visual_check_final/
```

File gốc `app/app.py` có SHA-256 `4c17e505926d56b42468c7780b9e07455aab58a121d97ae27754c076c4c6be0c`. Các log và bản trước khi sửa tiếp được giữ lại, không ghi đè kết quả cũ.

## Kiểm thử thực tế

Môi trường sử dụng: **Python 3.11.9, PySpark 3.5.3, Java 17.0.20.1, Streamlit 1.67.0**. Không cài mới hoặc nâng cấp thư viện.

| Kiểm thử | Kết quả | Bằng chứng |
|---|---|---|
| Cú pháp Python và cấu hình TOML | PASS | `final_verification.json` trong thư mục triển khai |
| `scripts/test_m5_demo.py` | **27/27 PASS** | `results/M5_demo/20261109_162900_4e8ecd38/summary.json` |
| `scripts/test_dashboard_ui.py` | **11/11 PASS** | `results/UI_redesign/20261109_163303_baca9457/summary.json` |
| Streamlit chạy thật + Agent API | **4/4 trang PASS**, không exception | `visual_check_final/agent_*.json`, `streamlit_server.log` |
| Chrome headless chạy thật | PASS, 7 ảnh, không lỗi console | `visual_check_final/visual_summary.json`, `browser_console.json` |
| Bố cục 1280×900, 1440×1100, 1920×1080 | PASS, không tràn ngang | `visual_check_final/overview_*.png` |

Bộ M5 đã dự đoán 19 tài khoản **Train thực**; kiểm tra CLI, API, PipelineModel trực tiếp, null/median, nhập tay, CSV và đầu vào không hợp lệ. Bộ giao diện bổ sung kiểm tra số liệu/chart thực, chuyển bốn trang khi chưa chạy Spark, suy luận CSV, bộ lọc nhãn và tìm ID, nội dung CSV tải xuống khớp bảng, chuyển CSV sang nhập tay và xóa kết quả cũ sau lỗi. Không có mô hình hoặc kết quả dự đoán giả trong các ca kiểm thử này.

Trong lần kiểm tra đầu, AppTest phát hiện thứ tự `sys.path` khiến `app.py` che package `app`; đã đưa thư mục gốc lên đầu trước khi import và chạy lại M5 thành công. Kiểm thử UI đầu tiên cũng dùng key để tìm bảng chỉ đọc, trong khi Streamlit 1.67 không đăng ký bảng đó như widget; bộ kiểm thử đã được sửa để nhận diện bảng bằng schema và tiếp tục đối chiếu chính xác từng hàng cùng CSV tải xuống. Log của các lần thất bại vẫn được giữ tại thư mục triển khai.

Chrome kiểm tra giao diện và điều hướng trên server cục bộ; suy luận thực và trạng thái kết quả được kiểm tra bằng Streamlit AppTest. Ảnh đã được xem lại ở trang tổng quan, nhập tay và trên màn hình laptop. Các tiến trình Streamlit/Chrome do kiểm thử tạo đã được dừng. Agent API chỉ bật cho tiến trình kiểm thử, không được bật trong cấu hình ứng dụng.

## Bảo toàn dữ liệu và mô hình

- Đối chiếu **235 checksum bàn giao M4**: không thay đổi, gồm đầy đủ sáu mô hình và kết quả chính thức; có **168 file native model**.
- Kiểm thử giao diện bảo vệ thêm `src/inference.py`, `predict_test.py` và ZIP M5 cũ, tổng **238 file**: không thay đổi.
- Kiểm tra toàn bộ **85 file trong `data/`** trước/sau suy luận: không thay đổi.
- ZIP bàn giao trước đây vẫn nguyên SHA-256 `d06b3f7eac2f0661810f2985bea30cd28d3929b103c8d3122165518705971c6b`.
- Không train lại, không chia lại Train/Test, không chấm lại Test, không sửa hợp đồng 20 đặc trưng hoặc code TV1. Không đưa dữ liệu/mô hình lên dịch vụ bên ngoài; font và tài nguyên giao diện được phục vụ cục bộ.
- `data/`, `models/`, `results/`, `.venv/` tiếp tục bị bỏ qua bởi Git. Cấu hình theme, CSS và code giao diện có thể đưa vào danh sách code để rà soát.

## Cách chạy

Mở PowerShell tại `E:\fake-account-detection`:

```powershell
$env:JAVA_HOME = 'E:\'
$env:HADOOP_HOME = 'C:\hadoop'
.\.venv\Scripts\python.exe -m streamlit run app/app.py --server.address 127.0.0.1 --server.port 8501
```

Mở `http://127.0.0.1:8501`. Chạy từ thư mục gốc để Streamlit đọc `.streamlit/config.toml`. Lần dự đoán đầu sẽ tải Spark/PipelineModel; các trang tổng quan/thông tin đọc artifact đã có.

Các lệnh kiểm tra lại:

```powershell
.\.venv\Scripts\python.exe scripts/test_m5_demo.py
.\.venv\Scripts\python.exe scripts/test_dashboard_ui.py --fixture results/M5_demo/20261109_130801_24b2cbf4/valid_B_real_train.csv
```

Không còn lỗi chặn chạy demo được phát hiện trong phạm vi kiểm tra này. ZIP M5 cũ là bản chụp trước thiết kế giao diện; nếu bàn giao giao diện mới bằng Drive, cần tạo phiên gói bàn giao mới và checksum mới, giữ ZIP cũ nguyên vẹn. Việc tạo lại gói không được thực hiện trong đợt thiết kế này.
