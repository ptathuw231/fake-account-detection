# TV2: repository, chạy thử và chuyển sang notebook 04

## Hiện trạng repository

`E:\fake-account-detection-main` hiện không có `.git`. Cả `git status` và `git remote -v` trả về “not a git repository”, nên không có remote hoặc mã commit để đối chiếu. Giữ nguyên thư mục này như bản làm việc đã có dữ liệu.

URL trong `C:\Users\HP\Downloads\Cach_chia_GitHub_Drive_Project19_final.docx`:

```text
https://github.com/ptathuw231/fake-account-detection.git
```

Đây là URL ghi trong tài liệu nhóm; phiên làm việc này chưa clone, chưa xác minh quyền truy cập từ xa, chưa commit/push/sync hoặc sửa file TV1.

## Clone sang thư mục riêng

Chạy trong PowerShell khi đã đăng nhập GitHub bằng tài khoản có quyền truy cập repo:

```powershell
$targetRepo = 'E:\fake-account-detection-team'
if (Test-Path -LiteralPath $targetRepo) {
    throw 'Thư mục đích đã tồn tại. Chọn một thư mục mới; không clone đè.'
}
git clone https://github.com/ptathuw231/fake-account-detection.git $targetRepo
git -C $targetRepo remote -v
git -C $targetRepo status --short
```

Kiểm tra `origin` đúng URL trên. Nếu repo private hoặc URL đã đổi, lấy lại quyền truy cập/URL từ nhóm; không tạo repo mới để thay thế.

Sau khi clone thành công:

1. So sánh các file TV2 giữa hai thư mục trước khi sao chép: `src/models.py`, `src/evaluate.py`, `src/splits.py`, `scripts/run_ml_drafts.py`, `notebooks/03_train_models.ipynb`. Chỉ chép file chưa có hoặc hợp nhất khác biệt sau khi xem nội dung; không ghi đè file TV1.
2. Sao chép, không di chuyển, các thư mục dữ liệu `data/M2`, `data/M3`, `data/M4` và các file `data/processed/train_ids.csv`, `test_ids.csv`, `split_manifest.json`. Nếu đích đã có dữ liệu, so SHA-256 trước; không thay thế bản khác nội dung.
3. Tạo `.venv` Python 3.11 riêng ở repo mới và cài từ `requirements.txt`; không sao chép `.venv` vì đường dẫn môi trường có thể gắn với thư mục cũ.
4. Đặt `JAVA_HOME=E:\` cho phiên chạy và xác nhận Java 17. Không dùng `JAVA_HOME=E:\bin\java.exe`.
5. Kiểm tra `.gitignore` đã có `data/`, `results/`, `models/`, `.venv/`. Chỉ stage code TV2; dữ liệu, mô hình, hình và bảng nháp giữ ở Drive theo tài liệu nhóm.

Thư mục cũ vẫn giữ nguyên để đối chiếu và khôi phục, không cần xóa hoặc đổi tên.

## Chạy code hiện tại

Trong `E:\fake-account-detection-main`:

```powershell
.\.venv\Scripts\python.exe scripts\run_ml_drafts.py --java-home E:\
```

Hoặc mở `notebooks/03_train_models.ipynb`, chọn kernel Python của `.venv` rồi chạy theo thứ tự. Notebook dùng chung các hàm với script; không cần chạy lại cả hai để tạo cùng một phiên kết quả.

- M2: chạy đủ LR/DT/RF, median Imputer, VectorAssembler, Scaler riêng LR và CV 3-fold; PASS dựa trên fit/CV/predict/evaluate thành công.
- M3: cùng quy trình, **chỉ chạy nháp** vì chưa lọc theo tweet. Không đưa kết quả vào bảng chính thức.
- Class weight tính từ outer train một lần, dùng chung các fold theo mục 5.6. Imputer/Scaler được fit lại trong mỗi fold; test chỉ dùng đánh giá.
- CV chọn F1_fake (lớp 1), không dùng weighted F1. Grid nhỏ chạy thử được ghi rõ trong báo cáo từng phiên.
- M4: chỉ kiểm tra và chuẩn bị split 80/20 theo group, seed 42; không fit sáu mô hình chính thức.

Mỗi phiên ghi vào thư mục mới `results/draft/<run_id>/`: CSV metric nháp, JSON tham số/CV, confusion matrix có chữ DRAFT và báo cáo Markdown. Không ghi vào `results.csv` chính thức. Notebook được lưu không có output theo quy tắc bàn giao code của nhóm.

## Cặp ID dùng cho notebook 04

Theo `config.PROCESSED` và mục 5.6 của hướng dẫn:

```text
data/processed/train_ids.csv
data/processed/test_ids.csv
data/processed/split_manifest.json
```

CSV chỉ có `id,group`; ID giữ string. Split dùng `train_test_split(test_size=0.2, stratify=group, random_state=42)` trên khóa đã sắp theo ID. Nhóm ít hơn 10 được gộp theo nhãn như hướng dẫn. Chỉ khóa tài khoản nhỏ được thu về driver; feature và huấn luyện vẫn dùng Spark.

Với 10.197 tài khoản, sklearn làm tròn số Test lên: **8.157 Train / 2.040 Test**. Script nạp lại CSV đã lưu, kiểm tra giao/mất/thừa ID, tính nhất quán group và việc A/B dùng chung danh sách; manifest ghi seed và SHA-256. Những lần sau giữ nguyên cặp ID, không chia lại để tìm kết quả tốt hơn.

Notebook 04 chưa được tạo/chạy ở bước này. Trước bước chính thức cần xác nhận M2/M3 đã PASS thực thi, M4 split PASS, đọc lại cặp ID đã khóa, đặt grid/quy tắc chọn F1_fake trước khi xem test và ghi commit/code cùng phiên bản dữ liệu để truy vết.
