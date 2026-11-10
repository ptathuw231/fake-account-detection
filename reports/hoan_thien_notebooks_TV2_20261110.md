# Hoàn thiện Notebook 03/04 TV2 — 10/11/2026

**PASS — hai notebook đã thực thi và lưu output thật ngay trong file .ipynb.**
Kernel: Python 3.11.9 của `.venv`, Spark 3.5.3, Java 17 và Hadoop Windows đã cấu hình.
Không commit, push hoặc merge; nhánh `tv2/m4-preparation`, HEAD vẫn `50080c4`.

## Markdown và thực thi

| Notebook | Markdown thêm | Tổng Markdown | Code chạy thành công | Cell có output | Bảng HTML | PNG nhúng | Error output |
|---|---:|---:|---:|---:|---:|---:|---:|
| 03 | 4 | 10 | 9/9 | 9 | 7 | 6 | 0 |
| 04 | 4 | 11 | 10/10 | 10 | 4 | 9 | 0 |

Mỗi cell code có Markdown riêng ngay trước, trình bày mục đích, đầu vào/biến,
công việc và đầu ra mong đợi. Các mục được đánh số liên tục; giữ nội dung đúng,
sửa lời mô tả lỗi thời về output trống và việc tạo lại split.

- Notebook 03: execution_count 1–9, thêm một cell kiểm tra dữ liệu M2/M3.
- Notebook 04: execution_count 1–10, thêm hai cell đọc bảng và hình artifact M4.
- Không có cell lỗi hoặc cell code chưa được thực thi. Hai nhánh huấn luyện
  chính thức và đánh giá Test của Notebook 04 được bỏ qua có chủ đích vì cờ False;
  các cell tương ứng đã chạy nhánh thông báo.

## Bảng và hình đã hiển thị

Notebook 03 in schema M2/M3; bảng dòng/cột/ID/null/nhãn; whitelist A 12/B 20 đặc
trưng; bảng LR/DT/RF cùng Accuracy, Precision_fake, Recall_fake, F1_fake, AUC,
CV F1_fake, thời gian và tham số; bảng fold; **6 confusion matrix DRAFT**. M2/M3
đều PASS thực sự, kết quả mới ở `results/draft/20261110_112204_130149`.
Không sử dụng chúng làm kết quả chính thức.

Phần M4 của Notebook 03 chỉ gọi loader đọc dữ liệu/split đã khóa, hiển thị bảng
kiểm tra datasets và group Train/Test 8.157/2.040. Không gọi hàm tạo/lưu split.

Notebook 04 hiển thị kiểm tra datasets/split/fold, kế hoạch sáu thí nghiệm và
smoke DT CV3 từ tối đa 600 tài khoản Train với lưu/tải/đối chiếu dự đoán. Cờ vẫn
là `RUN_OFFICIAL=False`, `RUN_MINIMAL_SMOKE=True`. Bảng sáu thí nghiệm, metric và
RF_B (50 cây, maxDepth 10) được **đọc lại** từ run `20261109_111834_1dc92972`;
không huấn luyện lại sáu mô hình, không dự đoán/đánh giá Test thêm lần nữa.

Các hình M4 nhúng gồm sáu confusion matrix và ba biểu đồ
`cv_f1_A_vs_B.png`, `test_metrics_A_vs_B.png`, `train_time_A_vs_B.png`.
SHA-256 toàn bộ 15 ảnh nhúng khớp PNG nguồn tương ứng. Output bảng/hình đã nằm
trong hai notebook, mở được bằng VS Code/Jupyter theo chuẩn nbformat4.

## Bản lịch sử và các file hỗ trợ cần đi cùng notebook

Manifest M4 cũ khóa SHA notebook 04. Việc lưu Markdown/output bắt buộc thay byte
notebook, nên cần lưu nguyên bản lịch sử tại:

`notebooks/history/04_cross_validation_official_20261109_111834_1dc92972.ipynb`

SHA-256 nguyên bản: `dc4a78c41a7942e8932ea68faae696f450da5894b6933ca093d5398db751b73d`.

Helper mới `src/handover_integrity.py` chỉ cho đúng cặp đường dẫn/digest này
đối chiếu bản lưu lịch sử. Các nguồn dữ liệu, split, model, metric và file khác
tiếp tục kiểm tra SHA nghiêm ngặt; không thay manifest hoặc coi notebook trình
bày mới là file nguyên bản. Dashboard công khai đường dẫn nguồn lịch sử đã dùng.

Ngoài hai notebook, những file thay đổi/thêm cần review cùng nhau:

- `notebooks/history/04_cross_validation_official_20261109_111834_1dc92972.ipynb` — thêm bản nguyên byte.
- `src/handover_integrity.py` — thêm bộ phân giải bằng chứng lịch sử giới hạn.
- `app/official_results.py` — đối chiếu bản lịch sử và cache cả hai phiên bản; không đổi giao diện.
- `scripts/test_m5_demo.py`, `scripts/test_dashboard_ui.py` — kiểm tra lịch sử và bảo vệ notebook hiện tại trước/sau test.
- `scripts/package_m5_handover.py` — tương thích nguồn lịch sử khi đóng gói trong tương lai; lần này không tạo ZIP.
- `scripts/smoke_notebook04.py` — chấp nhận output thật hợp lệ, từ chối output lỗi; giữ guard bằng AST.
- `reports/hoan_thien_notebooks_TV2_20261110.md` — báo cáo này.

## Kiểm thử và lỗi đã xử lý

Đã xác thực nbformat, AST, thứ tự execution_count, Markdown trước từng code cell,
output không lỗi, bảng/hình nhúng thật và **10 kiểm tra logic** tương thích snapshot.
Sau đó chạy lại **M5 27/27 PASS** và **Dashboard 11/11 PASS** để bảo đảm demo vẫn
dự đoán thực và chuyển trang/lọc/download/xóa kết quả cũ đúng.

- M5 mới: `results/M5_demo/20261110_113141_bf2cfe13/summary.json`.
- Dashboard mới: `results/UI_redesign/20261110_113246_d8ef0875/summary.json`.

Lần regression đầu phát hiện một vòng checksum ban đầu trong test M5 còn dùng
đường dẫn notebook mới. Đã sửa dùng proof lịch sử đã xác minh và chạy lại PASS;
log/summary FAIL ban đầu vẫn giữ nguyên. Đây là lỗi script kiểm tra, không phải
cell notebook, dữ liệu hoặc mô hình. Không có lỗi cell cần che hoặc tạo output mẫu.

## Bảo toàn và sẵn sàng review

Đã so sánh SHA của mọi file tồn tại trong `data/`, `models/`, `results/` trước
thực thi: **không thay đổi hoặc mất file cũ**; data/model inventory cũng giữ nguyên.
Số file gốc được đối chiếu: data=85, models=180, results=466.
Đủ 168 file native model và 235 bằng chứng M4 được xác minh (234 đường dẫn hiện
tại cộng notebook gốc lưu lịch sử). `train_ids.csv`, `test_ids.csv`,
`split_manifest.json`, kết quả M4 và cả hai ZIP M5 cũ giữ nguyên.

Code TV1, `src/inference.py`, `src/official_training.py`, `app/app.py`, CSS/theme
không thay đổi. Không stage hoặc commit. Hai notebook **đủ điều kiện commit và
gửi TV1 review cùng các file hỗ trợ ở trên**; giữ bản lịch sử/helper trong cùng
thay đổi để Dashboard và quy trình đối chiếu checksum tiếp tục hoạt động.

Sao lưu trước sửa, nhật ký kernel, JSON kiểm tra và kết quả chạy ở
`results/notebook_review/20261110_111935_c28476a9`; thư mục này được Git bỏ qua.

Cuối cùng chuẩn hóa hai notebook sang LF theo `.gitattributes`; đối chiếu JSON trước/sau giống hệt, không đổi cell, execution_count hoặc output. Checksum cuối lưu ở `final_verification_LF.json` trong thư mục kiểm tra.
