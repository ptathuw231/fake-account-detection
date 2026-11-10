# Sửa lỗi xác minh PipelineModel save/load — TV2

## Kết quả thực tế: PASS

Đã chạy lại đúng `.venv/Scripts/python.exe scripts/smoke_notebook04.py` trong `E:\fake-account-detection`.
Python **3.11.9**, Spark **3.5.3**, Java **17.0.20.1**, `JAVA_HOME=E:\`.
Kết thúc: `2026-11-09T11:05:06+07:00`. Exit code: **0**.
Phạm vi: DT trên bộ B, một bộ tham số × CV 3-fold và refit trên đúng **600 tài khoản Train thật**, seed 42, mỗi group 100 tài khoản.
Giữ 24 giá trị std_tweet_len thiếu và cột đánh dấu; Imputer trong Pipeline xử lý thành vector hữu hạn 20 chiều.
CV/refit mất 42.397 giây. Đây là smoke test, không phải kết quả chính thức M4.

## Nguyên nhân lỗi

Chạy chẩn đoán với code gốc tái hiện FAIL và ghi đúng **một** khác biệt:

| Stage | Tham số | Trước lưu | Sau tải | Kiểu / trạng thái |
|---|---|---|---|---|
| 0 — ImputerModel | outputCol | `Imputer_89764cc0d344__output` | `ImputerModel_2193a0973445__output` | str; isSet=False; hasDefault=True |

`HasOutputCol` tạo tên mặc định theo UID của wrapper. Khi load, `JavaParams._from_java()` tạo wrapper Python mới rồi `_resetUid()`;
chuỗi default đã tạo không được thay theo UID phục hồi. `_transfer_params_from_java()` giữ default đã có trong Python.
Trong pipeline này `inputCols/outputCols` được đặt tường minh cho 20 đặc trưng, nên `outputCol` đơn không được sử dụng.
Đây là khác biệt biểu diễn default không hoạt động, không phải thay đổi tham số đang dùng, thứ tự dictionary hay danh tính đối tượng Param.
`missingValue=NaN` đã được chuẩn hóa trong code cũ và không phải nguyên nhân lần này.

Nguồn kiểm chứng cục bộ: PySpark 3.5.3 `ml/param/shared.py:242`, `ml/wrapper.py:211`, `ml/wrapper.py:271`, `ml/param/__init__.py:571`.
Bằng chứng trước sửa: `E:\fake-account-detection\results\smoke_M4\20261109_105745_8600e7e9\parameter_differences.json`. Phiên FAIL cũ được giữ nguyên.

## Phần code đã sửa

Chỉ file chạy chính `src/official_training.py` thay đổi. Hàm cũ `_save_reload` ở dòng 408 (raise tại dòng 417); sau sửa bắt đầu dòng **544**.

- Dòng **364**: `_parameter_snapshot` dùng `extractParamMap()`, `getOrDefault()`, `isSet()`, `hasDefault()` để ghi giá trị hiệu lực, kiểu và nguồn explicit/default theo tên tham số.
- Dòng **381**: ngoại lệ hẹp cho duy nhất default `ImputerModel.outputCol` sinh từ UID, chỉ khi hai phía cùng dùng inputCols/outputCols tường minh và giống nhau, không đặt inputCol/outputCol đơn.
- Dòng **407**: `_compare_pipeline_parameters` kiểm tra số và thứ tự/loại stage, mọi tham số hiệu lực, ghi chi tiết tất cả sai lệch. Thay đổi tham số hoạt động vẫn FAIL.
- Dòng **485**: `_compare_predictions` kiểm tra số dòng, ID không rỗng/không trùng, anti-join hai chiều, prediction chính xác, vector hai chiều hữu hạn, rawPrediction/probability theo sai số số học.
- Dòng **544**: `_save_reload` giữ Spark save/load thật, kiểm tra pipeline trước/sau, ghi báo cáo riêng và chỉ PASS sau khi tất cả kiểm tra thành công.

Đối chiếu AST xác nhận các hàm đã tồn tại khác giữ nguyên, bao gồm sampler 600 Train, CV/grid, class weight, chia Train/Test và luồng đánh giá Test.
Thêm bốn helper kiểm tra và import `re`; không sửa models.py, config.py, notebook hoặc code TV1.
5 kiểm tra hồi quy tham số đều đạt: default UID không hoạt động được chấp nhận; thay strategy, thứ tự outputCols, outputCol đặt tường minh hoặc số stage đều bị FAIL đúng yêu cầu.
Log hồi quy: `E:\fake-account-detection\results\verification_repair\20261109_110324_c36ef9e4\parameter_regressions.log`. Không tạo DataFrame giả hoặc fit mô hình trong các kiểm tra hồi quy này.

## Kết quả lưu/tải và đối chiếu 600 Train

| Kiểm tra | Trước lưu | Sau tải | Kết quả |
|---|---:|---:|---|
| Số stage | 3 | 3 | PASS |
| Số dòng | 600 | 600 | PASS |
| ID duy nhất | 600 | 600 | PASS |
| ID thiếu/thừa so với cùng reference Train | 0/0 | 0/0 | PASS |
| Output null/NaN/vô cực/sai chiều | 0 | 0 | PASS |

Loại stage hai phía: ImputerModel → VectorAssembler → DecisionTreeClassificationModel. Không có sai khác tham số hoạt động.
Default outputCol không dùng được ghi rõ trong báo cáo, không loại bỏ kiểm tra tham số.

| Đầu ra | Số hàng sai khác vượt yêu cầu | Sai số tuyệt đối lớn nhất |
|---|---:|---:|
| prediction (phải bằng tuyệt đối) | 0 | 0 |
| rawPrediction | 0 | 0.0 |
| probability | 0 | 0.0 |

Ngưỡng: `abs(after-before) <= 1e-12 + 1e-10 * abs(before)` cho mỗi phần tử rawPrediction/probability.
Số hàng khác ngay cả khi so sánh chính xác: rawPrediction=0, probability=0.
SHA-256 danh sách 600 ID reference đã sắp xếp: `0c0c6c2db8ca2da06f30d1506b0fcbdd3e5429341dd67a5623c662092289bd07`.

## Bảo toàn và phạm vi

- 85 file dữ liệu giữ nguyên checksum; không thêm/xóa/sửa dữ liệu. Train/Test vẫn **8157/2040** theo split đã khóa.
- 88 file có sẵn dưới results/ (gồm model trong các phiên smoke cũ) và 0 file dưới models/ giữ nguyên checksum.
- 12 file Git đang theo dõi/code TV1 giữ nguyên checksum; Git index không thay đổi.
- Code trước sửa: `E:\fake-account-detection\results\verification_repair\20261109_110324_c36ef9e4\official_training_before.py`.
- Notebook 04 giữ nguyên byte, output trống, **RUN_OFFICIAL=False**.
- Không chạy 6 thí nghiệm chính thức; không transform/đánh giá mô hình trên Test; không commit/push.
- Không còn lỗi chặn trong smoke DT này. Sáu thí nghiệm chính thức vẫn chưa được chạy; PASS này xác nhận luồng smoke và lưu/tải trên 600 Train.

## File bằng chứng mới

- Tổng hợp smoke: `E:\fake-account-detection\results\smoke_M4\20261109_110406_f52378de\smoke_summary.json`
- Chi tiết tham số: `E:\fake-account-detection\results\smoke_M4\20261109_110406_f52378de\model_parameter_comparison.json`
- Chi tiết ID/dự đoán: `E:\fake-account-detection\results\smoke_M4\20261109_110406_f52378de\model_prediction_comparison.json`
- Log Terminal đầy đủ: `E:\fake-account-detection\results\verification_repair\20261109_110324_c36ef9e4\smoke_terminal.log`
- Kiểm tra bảo toàn checksum: `E:\fake-account-detection\results\verification_repair\20261109_110324_c36ef9e4\repair_verification.json`

Báo cáo migration và kết quả FAIL lịch sử được giữ nguyên; tài liệu này ghi trạng thái mới nhất của bản sửa.
