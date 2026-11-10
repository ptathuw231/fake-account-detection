# Danh sách code TV2 để review và commit

Repository: `https://github.com/ptathuw231/fake-account-detection.git`. Nhánh: **`tv2/m4-preparation`**.

Danh sách đã cập nhật sau thiết kế Dashboard và review bàn giao Git ngày 09/11/2026. Chỉ stage đúng 34 file dưới đây. **Chưa commit, push hoặc merge**; chờ người phụ trách xác nhận staged diff. Chi tiết kiểm thử và phát hiện review: [kiểm tra trước commit](kiem_tra_truoc_commit_TV2_20261109.md).

## Allowlist chính xác — 34 file

- `.gitattributes`
- `.streamlit/config.toml`
- `README_M5.md`
- `requirements_m5_snapshot.txt`
- `predict_test.py`
- `app/__init__.py`
- `app/app.py`
- `app/dashboard.css`
- `app/official_results.py`
- `src/models.py`
- `src/evaluate.py`
- `src/splits.py`
- `src/official_training.py`
- `src/inference.py`
- `scripts/check_processed_data.py`
- `scripts/verify_m2_m3_m4.py`
- `scripts/run_ml_drafts.py`
- `scripts/smoke_notebook04.py`
- `scripts/run_official_m4.py`
- `scripts/summarize_official_m4.py`
- `scripts/test_m5_demo.py`
- `scripts/test_dashboard_ui.py`
- `scripts/package_m5_handover.py`
- `notebooks/03_train_models.ipynb`
- `notebooks/04_cross_validation.ipynb`
- `reports/kiem_tra_M2_M3_M4.md`
- `reports/huong_dan_clone_va_chay_TV2.md`
- `reports/migration_TV2_notebook04.md`
- `reports/sua_loi_save_reload_20261109.md`
- `reports/bao_cao_M4_chinh_thuc_20261109_111834_1dc92972.md`
- `reports/kiem_thu_M5_20261109_130801_24b2cbf4.md`
- `reports/thiet_ke_lai_Streamlit_20261109.md`
- `reports/danh_sach_commit_M5.md`
- `reports/kiem_tra_truoc_commit_TV2_20261109.md`

`requirements.txt`, `README.md`, `config.py`, hợp đồng, các notebook 00–02 và code TV1 không có nội dung thay đổi trong commit này. Hai notebook TV2 có output trống; notebook 04 giữ `RUN_OFFICIAL = False`. `.gitattributes` giữ đúng LF/CRLF của source đã khóa để clone trên Windows không làm sai checksum provenance; không cần sửa các file TV1 hoặc sửa manifest M4.

## Những gì đã được rà soát

Pipeline ML, split đã khóa, backend RF_B, CLI và bốn trang Dashboard; package Drive cần đủ CSS/helper/theme; notebook không chứa output hay attachment dữ liệu. Không thêm dữ liệu mẫu, metric giả hoặc file bí mật. README được cập nhật cho giao diện mới và kiểm thử Dashboard.

Script đóng gói bắt buộc có `app/__init__.py`, `app/official_results.py`, `app/dashboard.css`, `.streamlit/config.toml` bên cạnh `app/app.py`. Hai script kiểm thử M5/Dashboard tôn trọng `JAVA_HOME`/`HADOOP_HOME` của người nhận. Checker dữ liệu cũ đã được sửa để báo FAIL khi tập ID A/B khác nhau hoặc thiếu ID từ accounts.

## Review staged diff trước khi đồng ý commit

Chạy tại thư mục repository. Các lệnh dưới đây chỉ đọc trạng thái/diff:

```powershell
git branch --show-current
git status --short
git diff --cached --name-status
git diff --cached --stat
git diff --cached --check
git diff --cached
git ls-files -- data models results .venv
```

Lệnh cuối phải không liệt kê artifact hoặc virtualenv. Không dùng `git add .`, `git add -A`, `git add -f` hoặc `git add --renormalize .`. Chỉ add từng file thuộc allowlist khi cần cập nhật staged diff sau review. Không chạy notebook 04 để test commit vì đây là source huấn luyện chính thức; các kiểm thử suy luận dùng mô hình đã lưu.

Commit message đề xuất:

```text
feat(tv2): deliver M4 training workflow and M5 RF_B dashboard
```

## Artifact và giới hạn bàn giao

`data/`, `models/`, `results/`, `.venv/`, `spark_tmp/`, ZIP, Parquet và CSV bị Git bỏ qua; không nằm trong staged allowlist. Dữ liệu M2/M3/M4, split, sáu PipelineModel, metric, biểu đồ, manifest và log được bàn giao qua Drive theo README. Clone code chưa đủ để chạy demo nếu chưa nhận bộ artifact chính thức.

Các đường dẫn tuyệt đối trong báo cáo và metadata là lịch sử phiên chạy hoặc ví dụ cấu hình Windows. Code demo tìm artifact tương đối theo repository và tôn trọng Java/Hadoop đã cấu hình. Script ML/tổng hợp lịch sử vẫn giữ cấu hình máy gốc đã khóa checksum; không sửa các file đó để che đường dẫn lịch sử. ZIP Drive cũ vẫn là bản trước thiết kế giao diện, không được ghi đè. Khi cần chuyển giao bản UI mới qua Drive, tạo phiên gói mới bằng script đã cập nhật và đối chiếu checksum mới.

Không khẳng định quyền push hoặc nhánh đã đồng bộ remote nếu chưa kiểm tra mạng/xác thực. Việc chuẩn bị này chỉ kiểm tra origin cấu hình, nhánh hiện tại và nội dung staged; chưa gọi commit/push/merge hoặc thay đổi remote.
