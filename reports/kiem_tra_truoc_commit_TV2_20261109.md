# Kiểm tra trước commit code TV2 — 09/11/2026

**Kết luận: sẵn sàng để người phụ trách xác nhận commit local trên `tv2/m4-preparation`.** Đã stage đúng 34 file trong [allowlist](danh_sach_commit_M5.md); chưa commit, push hoặc merge. Artifact, dữ liệu và code TV1 được bảo toàn.

## Repository và phạm vi Git

- Repository làm việc: `E:\fake-account-detection`.
- Origin cấu hình: `https://github.com/ptathuw231/fake-account-detection.git`, không chứa thông tin đăng nhập trong URL.
- Nhánh: `tv2/m4-preparation`; HEAD ban đầu vẫn là `ea7cbadbccb6d4209619fcf472bb6cac62f0b1bd`.
- Chưa cấu hình upstream cho nhánh TV2. Không fetch hoặc liên hệ remote trong bước này; chưa xác thực quyền push hay tình trạng mới nhất trên GitHub.
- Toàn bộ thay đổi staged là code/tài liệu TV2 và `.gitattributes` phục vụ checksum. Không có thay đổi staged đối với file TV1 đã được theo dõi.
- `git diff --cached --check`: PASS. Không có `data/`, `models/`, `results/`, `.venv/`, `spark_tmp/`, CSV, Parquet, ZIP hoặc file credential trong staged diff.

## Những vấn đề review đã xử lý

| Phát hiện | Cách xử lý |
|---|---|
| `core.autocrlf=true` có thể đổi LF/CRLF khi clone, làm sai checksum source M4 | Thêm `.gitattributes`: code TV2 dùng LF; giữ CRLF của 11 file TV1 hiện tại và báo cáo M4 đã khóa. Không sửa nội dung file TV1 hoặc manifest |
| Script tạo gói Drive chưa thu thập đầy đủ Dashboard | Bắt buộc thêm `app/__init__.py`, `app/official_results.py`, `app/dashboard.css`, `.streamlit/config.toml` và `.gitattributes` |
| Hai script kiểm thử ghi đè Java/Hadoop của người nhận | Tôn trọng `JAVA_HOME`/`HADOOP_HOME` đã cấu hình; giữ mặc định Windows hiện tại khi chưa đặt |
| Test Dashboard bắt buộc ZIP bàn giao cũ dù không dùng ZIP để dự đoán | ZIP cũ chỉ được kiểm tra khi có sẵn; nếu có, vẫn bắt buộc đúng SHA-256 và giữ nguyên sau kiểm thử. Tất cả kiểm tra suy luận/artifact M4 vẫn bắt buộc |
| `check_processed_data.py` chỉ in chênh lệch ID A/B hoặc thiếu ID accounts | Bổ sung issue để CLI trả FAIL cho cả hai trường hợp; kiểm tra với các tập con trong bộ nhớ lấy từ Train thật |
| README và danh sách commit chưa phản ánh UI mới | Bổ sung bốn trang Dashboard, kiểm thử UI, đủ file CSS/theme/helper và allowlist 34 file |

Review không phát hiện token, mật khẩu, private key hoặc URL chứa user/password trong các file dự kiến stage. Các notebook không có output, execution count hay attachment dữ liệu; notebook 04 vẫn mặc định `RUN_OFFICIAL = False`.

## Kiểm thử mới nhất

Môi trường: `.venv` Python 3.11.9, Spark 3.5.3, Java 17.0.20.1, Streamlit 1.67.0.

| Kiểm tra | Kết quả | Bằng chứng |
|---|---|---|
| M5: CLI, API, PipelineModel, nhập tay/CSV, dữ liệu không hợp lệ, Streamlit | **27/27 PASS** | `results/M5_demo/20261109_182923_4bda232a/summary.json` |
| Dashboard: bốn trang, KPI/chart chính thức, suy luận thực, lọc/tải CSV, xóa kết quả cũ | **11/11 PASS** | `results/UI_redesign/20261109_183033_1576c493/summary.json` |
| Cú pháp Python | **18 file PASS** | `source_review.json` |
| Notebook 03/04 | **2 notebook PASS**, output trống, AST hợp lệ | `source_review.json` |
| TOML theme và quét mẫu credential | PASS, không phát hiện mẫu credential | `source_review.json` và `staged_review.json` |
| Checkout thử với `core.autocrlf=true` và `false` | **PASS cả hai** | `checkout_autocrlf_true/`, `checkout_autocrlf_false/` trong thư mục kiểm tra |
| Checker ID: tập giống nhau; A/B khác nhau; A/B cùng thiếu ID accounts | **3/3 PASS**, phát hiện đúng lỗi ở các ca âm | `source_review.json` |
| Thu thập nguồn gói Drive | PASS, có đủ Dashboard và toàn bộ 34 file allowlist | `staged_review.json` |
| Thư viện môi trường | `pip check`: **No broken requirements found** | Đã chạy trực tiếp trong `.venv` |
| Diff staged | `git diff --cached --check`: **PASS**, đúng 34 file | `staged_review.json`, `staged_files.txt` |

M5/Dashboard sử dụng 19 tài khoản Train thật qua RF_B đã lưu, không train lại hoặc chấm lại Test. Checker ID dùng ba tài khoản Train thật; các tập con được tạo trong bộ nhớ để xác minh phát hiện thiếu ID, không tạo dữ liệu giả hoặc ghi sửa dữ liệu nguồn.

Các bằng chứng `source_review.json`, `staged_review.json`, `staged_files.txt`, log và bản sao trước khi sửa nằm tại:

```text
results/Git_preparation/20261109_182847_f23c0c2c/
```

Thư mục này được Git bỏ qua. Staged diff chứa báo cáo và code; không chứa log kiểm thử hoặc tài khoản fixture.

## Bảo toàn và khả năng clone

- **235 hash bàn giao M4** còn khớp, đủ sáu PipelineModel và 168 file native model.
- Kiểm tra thêm `src/inference.py`, `predict_test.py` và ZIP M5 cũ: tổng **238 file bảo vệ** không thay đổi.
- Toàn bộ **85 file dữ liệu** giữ nguyên tên và SHA-256.
- Checkout thử khớp byte của **11 source/document M4 đã khóa** và hai file suy luận M5, đồng thời khớp toàn bộ 12 file TV1 đã được theo dõi. Thử cả hai chế độ autocrlf để kiểm tra quy tắc EOL.
- Không thay đổi model, grid CV, Train/Test, hợp đồng, notebook 04 hoặc kết quả chính thức. Không gọi train hoặc đánh giá Test trong lần chuẩn bị commit này.

## Đường dẫn và giới hạn còn lại

Code demo định vị artifact tương đối theo thư mục repository đang chạy. Java/Hadoop có thể đặt bằng biến môi trường. Các đường dẫn `E:\`, `C:\hadoop` trong README là ví dụ/default Windows đã kiểm thử, có hướng dẫn thay đổi.

Các báo cáo cũ, metadata và source ML lịch sử giữ đường dẫn máy gốc, kể cả đường dẫn Downloads của tài liệu hướng dẫn. Những đường dẫn này không chứa credential. Notebook 03/04 và launcher/tổng hợp M4 lịch sử vẫn mang cấu hình máy gốc đã khóa; đặc biệt script tổng hợp cũ không được coi là công cụ chạy lại di động trên máy mới. Giữ chúng để tái hiện phiên M4, không sửa source đã khóa để đổi đường dẫn. Demo M5 không cần gọi lại các script này.

Clone Git chỉ có code. TV1 vẫn cần nhận artifact qua Drive để tải RF_B và đọc metric chính thức. ZIP M5 cũ giữ nguyên; đợt này chỉ sửa logic thu thập nguồn của packager và kiểm tra danh sách nguồn, không tạo/upload ZIP mới.

**Commit local:** sẵn sàng sau khi người phụ trách duyệt 34 file staged. **Push:** chỉ thực hiện sau khi được đồng ý; quyền ghi remote và đồng bộ nhánh chưa được kiểm tra trong đợt chuẩn bị này.

Commit message đề xuất:

```text
feat(tv2): deliver M4 training workflow and M5 RF_B dashboard
```
