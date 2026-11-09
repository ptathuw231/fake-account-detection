# Demo M5 — Fake Account Detection (TV2)

Demo dùng **PipelineModel RF_B đã lưu**, run `20261109_111834_1dc92972`, 50 cây, `maxDepth=10`. Mô hình được chọn bằng CV trên Train trước khi mở Test. CLI và ứng dụng chỉ tải mô hình rồi `transform`; không huấn luyện lại.

## 1. Chuẩn bị trên Windows

Môi trường đã kiểm thử: Python **3.11.9**, PySpark **3.5.3**, Java **17**, Hadoop Windows có `winutils.exe` và `hadoop.dll`. Chạy từ thư mục repository, ví dụ `E:\fake-account-detection`.

Nếu đã có `.venv` của dự án thì dùng trực tiếp interpreter đó. Trên máy mới, tạo `.venv` bằng Python 3.11 đã cài (`py -3.11 -m venv .venv`, hoặc chỉ định đầy đủ đường dẫn `python.exe` 3.11), rồi cài:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Không sao chép `.venv` từ máy khác. Bản chụp phiên bản đã kiểm thử nằm trong `requirements_m5_snapshot.txt`; có thể cài file này trên máy mới để tái tạo các thư viện Python của demo. Java/Hadoop được cấu hình riêng.

Trong PowerShell, cấu hình cho phiên Terminal hiện tại:

```powershell
cd E:\fake-account-detection
$env:JAVA_HOME = 'E:\'
$env:HADOOP_HOME = 'C:\hadoop'
$env:Path = "$env:JAVA_HOME\bin;$env:HADOOP_HOME\bin;$env:Path"
$env:PYSPARK_PYTHON = "$PWD\.venv\Scripts\python.exe"
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
& "$env:JAVA_HOME\bin\java.exe" -version
.\.venv\Scripts\python.exe --version
```

`JAVA_HOME` là thư mục JDK chứa `bin\java.exe`, không phải đường dẫn tới chính file `java.exe`. Đổi hai thư mục Java/Hadoop cho đúng máy TV1 nếu chúng được cài ở vị trí khác. `winutils.exe` và `hadoop.dll` cần tương thích Hadoop **3.3.4** đi kèm Spark đang dùng.

Giữ nguyên cấu trúc artifact sau khi giải nén gói Drive vào repository:

```text
models/M4/20261109_111834_1dc92972/RF_B/          # toàn bộ PipelineModel, không chỉ file metadata
results/M4/20261109_111834_1dc92972/plan.json
results/M4/20261109_111834_1dc92972/selection_complete.json
results/M4/20261109_111834_1dc92972/selection_RF_B.json
results/M4/20261109_111834_1dc92972/primary_model_locked.json
results/M4/20261109_111834_1dc92972/evaluation_complete.json
```

Backend kiểm tra danh tính mô hình và checksum artifact trước khi dự đoán. Gói bàn giao có đầy đủ sáu mô hình và kết quả để đối chiếu; demo chỉ dùng RF_B. Các đường dẫn nguồn tuyệt đối trong JSON là provenance lịch sử; demo định vị artifact theo repository đang chạy.

Giữ cả dữ liệu M4, ba file split và source/config/hợp đồng trong gói; bộ kiểm tra đối chiếu checksum các file nguồn đã khóa trong provenance. Không chỉ chép riêng thư mục RF_B rồi bỏ các file bằng chứng đi.

## 2. Đầu vào CSV và nhập tay

CSV phải có header và **đủ 20 tên đặc trưng** dưới đây; thứ tự cột có thể khác. Giá trị là số đã được TV1 trích xuất/xử lý đúng hợp đồng. Dấu thập phân là dấu chấm, phân cách cột bằng dấu phẩy, mã hóa UTF-8/UTF-8 BOM.

```text
statuses_count,followers_count,friends_count,favourites_count,listed_count,follower_friend_ratio,has_description,description_len,has_url,screen_name_len,digits_in_name,default_profile_image,avg_tweet_len,std_tweet_len,retweet_ratio,url_ratio,hashtag_ratio,mention_ratio,duplicate_ratio,std_tweet_len_missing
```

- `id`, `group`, `label` là metadata tùy chọn, không vào vector đặc trưng. `id` được giữ dưới dạng chuỗi khi có.
- Có thể để trống giá trị số cần impute, nhưng không được bỏ hẳn một cột đặc trưng. Median từ **Pipeline đã học trên Train** được dùng; không tính median mới trên dữ liệu demo.
- `std_tweet_len_missing` phải là 0 hoặc 1 và khớp việc `std_tweet_len` có thiếu hay không. Trong form nhập tay, ứng dụng tạo cờ này tự động.
- Đầu vào trống hoàn toàn, tên cột trùng, chuỗi không phải số, vô cực, cờ thiếu mâu thuẫn hoặc quá **10.000 hàng/lần** sẽ bị từ chối. Các cột nội bộ như `cv_fold`, `class_weight`, `__tv2_*` không được nhập như đặc trưng.
- CSV chỉ có header có thể tải từ giao diện để điền bằng đặc trưng thật. File đó chưa chứa tài khoản và chưa thể dự đoán.

Ứng dụng nhận đặc trưng đã xử lý hoặc nhập tay; chưa có pipeline thu thập/trích xuất từ URL tài khoản mạng xã hội. Không nhập URL thay cho đặc trưng.

## 3. Chạy CLI

```powershell
.\.venv\Scripts\python.exe predict_test.py --input 'C:\duong_dan\features_B_da_xu_ly.csv'
```

Kết quả mặc định nằm trong một thư mục phiên mới dưới `results/demo/`. Có thể chỉ định file đầu ra mới:

```powershell
.\.venv\Scripts\python.exe predict_test.py --input 'C:\duong_dan\features_B_da_xu_ly.csv' --output 'results\demo\lan_demo_moi\predictions.csv'
```

Không dùng file đầu ra đã tồn tại. CLI không cho ghi vào dữ liệu, model hoặc thư mục kết quả M4 chính thức.

Đầu ra có `row_index`, `id` nếu cung cấp, `prediction` (0=thật, 1=giả), `result_vi`, `probability_real`, `probability_fake`, `model_run_id`. `probability_fake` là điểm lớp giả do Random Forest trả về; đây chưa phải xác suất được hiệu chỉnh hay bảo đảm tài khoản chắc chắn thật/giả.

## 4. Chạy Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Mở `http://127.0.0.1:8501` trong trình duyệt. Chạy lệnh từ thư mục gốc repository để Streamlit đọc `.streamlit/config.toml`. Dashboard có bốn trang:

- **Tổng quan:** KPI, sáu kết quả CV và confusion matrix lấy từ artifact M4 chính thức đã đối chiếu checksum.
- **Dự đoán tài khoản:** chọn Upload CSV hoặc Nhập thủ công, sau đó bấm **Phân tích tài khoản**. Form nhập tay chia theo hồ sơ, người theo dõi và hành vi tweet.
- **Phân tích kết quả:** xem nhãn thật/giả, điểm lớp giả, biểu đồ, lọc nhãn/tìm ID và tải CSV khớp bộ lọc. Gửi đầu vào mới không hợp lệ sẽ xóa kết quả cũ ở mọi trang/chế độ.
- **Thông tin mô hình:** tham số RF_B, quy trình Train/Test, so sánh sáu thí nghiệm và giải thích metric.

Lần dự đoán đầu tiên cần thời gian khởi tạo Spark và tải model; các lần sau dùng model đã cache. Sidebar phân biệt artifact đã xác minh với mô hình thực sự được tải vào Spark. Dừng bằng `Ctrl+C` trong Terminal. Giữ đủ `app/app.py`, `app/__init__.py`, `app/official_results.py`, `app/dashboard.css` và `.streamlit/config.toml` khi sao chép code demo.

## 5. Kiểm thử và artifact chính thức

```powershell
.\.venv\Scripts\python.exe scripts/test_m5_demo.py
```

Kiểm thử dùng tài khoản thật từ Train M4, kiểm tra đầu vào hợp lệ/không hợp lệ, CLI, Streamlit AppTest và HTTP health của server thật. Kết quả được ghi vào phiên riêng trong `results/M5_demo/`, không sửa tập Test hoặc kết quả M4. Không dùng số liệu demo để thay thế báo cáo chính thức.

Sau khi M5 PASS, dùng `valid_B_real_train.csv` trong thư mục phiên vừa in ra để kiểm tra dashboard. Thay `MA_PHIEN_VUA_PASS` bằng mã phiên thực tế:

```powershell
.\.venv\Scripts\python.exe scripts/test_dashboard_ui.py --fixture 'results/M5_demo/MA_PHIEN_VUA_PASS/valid_B_real_train.csv'
```

Bộ kiểm tra dashboard kiểm tra đủ bốn trang, số liệu/chart chính thức, suy luận CSV/nhập tay, bộ lọc và CSV tải xuống, xóa kết quả cũ sau lỗi; bằng chứng nằm trong phiên mới ở `results/UI_redesign/`. Hai script tôn trọng `JAVA_HOME` và `HADOOP_HOME` đã cấu hình; giá trị dự phòng là `E:\` và `C:\hadoop`. ZIP bàn giao M5 cũ không phải điều kiện để chạy dashboard test trên máy mới; nếu ZIP đó có sẵn, checksum của nó vẫn bắt buộc khớp bản đã khóa.

Backend và dashboard cần bộ artifact chính thức đầy đủ, gồm `handover_manifest.json`, JSON/biểu đồ M4, dữ liệu M4 và split đã khóa. Clone Git chỉ mang code; nhận artifact qua Drive trước khi chạy demo. Tham khảo [báo cáo giao diện](reports/thiet_ke_lai_Streamlit_20261109.md).

M4 chính thức: `results/M4/20261109_111834_1dc92972/results.csv`, sáu PipelineModel trong `models/M4/20261109_111834_1dc92972/`, báo cáo và biểu đồ trong `M5_summary/`. Các manifest SHA-256 giúp kiểm tra artifact giữ nguyên.

## 6. Bàn giao và Git

Chỉ commit code, notebook đã xóa output và tài liệu theo `reports/danh_sach_commit_M5.md` trên nhánh `tv2/m4-preparation`. Không commit `data/`, `models/`, `results/`, `.venv/`; không dùng `git add .` khi chưa xem danh sách.

Tạo gói Drive từ một phiên kiểm thử PASS:

```powershell
.\.venv\Scripts\python.exe scripts/package_m5_handover.py --project-root . --test-evidence 'results\M5_demo\MA_PHIEN\summary.json'
```

Gói ZIP, manifest file bên trong và checksum ZIP được ghi trong `results/M5_handover/MA_PHIEN_MOI/`. Tải gói này lên Drive theo quy trình nhóm; script không tự upload hoặc gửi tin nhắn cho TV1. TV1 đối chiếu checksum ZIP trước giải nén, rồi đối chiếu manifest từng file sau giải nén. Không giải nén đè lên một project đang có thay đổi chưa kiểm tra.

Các báo cáo M2–M5 và metadata giữ đường dẫn máy nguồn để đối chiếu lịch sử. Code suy luận định vị artifact theo repository hiện tại; Java/Hadoop của demo có thể cấu hình bằng biến môi trường. Script chạy huấn luyện/tổng hợp lịch sử và notebook 03/04 vẫn giữ cấu hình Windows đã khóa của phiên M4; chúng không cần chạy lại để dùng demo. Không sửa các file ML đã khóa checksum chỉ để đổi đường dẫn máy.
