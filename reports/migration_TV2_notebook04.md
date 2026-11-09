# TV2 — chuyển repo chính thức và chuẩn bị notebook 04

Repository: `E:\fake-account-detection`. Nhánh: `tv2/m4-preparation`.

Origin: `https://github.com/ptathuw231/fake-account-detection.git`. Commit gốc: `ea7cbadbccb6d4209619fcf472bb6cac62f0b1bd`.

Không commit, stage hoặc push; không sửa file TV1. Nhánh main không đổi.

## Chuyển code và dữ liệu: PASS

Đã sao chép/đối chiếu SHA-256 **116 file** trước và sau chuyển. File gốc tại thư mục cũ vẫn nguyên vẹn; các file TV1 trong checkout mới giữ nguyên byte so với Git lúc bắt đầu.

Code/báo cáo TV2 đã chuyển:

- `src/models.py`
- `src/evaluate.py`
- `src/splits.py`
- `scripts/run_ml_drafts.py`
- `scripts/check_processed_data.py`
- `scripts/verify_m2_m3_m4.py`
- `notebooks/03_train_models.ipynb`
- `reports/kiem_tra_M2_M3_M4.md`
- `reports/huong_dan_clone_va_chay_TV2.md`

Dữ liệu: toàn bộ `data/M2`, `data/M3`, `data/M4`, `data/processed` (gồm train_ids.csv, test_ids.csv, split_manifest.json). Đã giữ nguyên sidecar, không lồng đôi thư mục.

Kết quả nháp M2/M3 và log được sao chép dưới `results/draft/20261108_220722_643941` và `results/`; chỉ lưu lịch sử, không dùng làm kết quả M4 chính thức.

Manifest đầy đủ: `E:\fake-account-detection\results\migration\20261108_224907\migration_manifest.json`.

## Môi trường mới và smoke test: PASS

- `.venv` được tạo mới bằng Python 3.11.9, không sao chép venv cũ.
- Cài từ requirements.txt nguyên bản của repo; `pip check` không có xung đột.
- Runtime xác nhận Spark 3.5.3 và Java 17.0.20.1, JAVA_HOME=E:\.
- Module TV2/config được import từ repo mới; interpreter thuộc `.venv` mới.
- Smoke thực tế: DT trên M2, 1 bộ tham số × CV 3-fold, refit và dự đoán 288 dòng holdout thành công. Không huấn luyện lại toàn bộ M2/M3; metric smoke là nháp.
- `.gitignore` bảo vệ data/, results/, models/, .venv/; không có artifact nhạy cảm được Git theo dõi.

Danh sách package: `E:\fake-account-detection\results\migration\20261108_224907\installed_packages.txt`; log: `E:\fake-account-detection\results\migration\20261108_224907\smoke_test.log`.

## M4: dùng lại split đã khóa

**Train 8157 / Test 2040**. Giao/mất/thừa ID đều bằng 0, group nhất quán. A và B dùng đúng cùng danh sách. Không gọi lại hàm chia dữ liệu.

| Group | Train | Test |
|---|---:|---:|
| fake_followers | 2562 | 640 |
| genuine_accounts | 866 | 217 |
| social_spambots_1 | 793 | 198 |
| social_spambots_2 | 2765 | 692 |
| social_spambots_3 | 371 | 93 |
| traditional_spambots_1 | 800 | 200 |

Ba file `data/processed/train_ids.csv`, `test_ids.csv`, `split_manifest.json` giữ nguyên SHA-256. Trường source tuyệt đối trong manifest là thông tin nguồn gốc cũ; việc đọc dùng đường dẫn repo mới và kiểm tra nội dung bằng checksum.

## Notebook 04

Đã tạo `notebooks/04_cross_validation.ipynb`; nbformat/cú pháp: **PASS**. Output trống; kernel phải là `.venv` mới.

- Thêm `src/official_training.py` và `scripts/smoke_notebook04.py`.
- Sáu thí nghiệm LR_A, DT_A, RF_A, LR_B, DT_B, RF_B. Grid chính thức đóng băng trước fit/Test: LR regParam=[0,0.01,0.1]; DT maxDepth=[5,10]; RF numTrees=[50,100] × maxDepth=[5,10].
- CV 3-fold trên Train, chọn theo F1_fake=label1; trọng số lớp tính một lần từ Train, dùng chung A/B. Fold ID dùng chung A/B; Imputer median và scaler LR nằm trong Pipeline, được fit lại ở từng fold.
- Không đưa id/group/label/cv_fold/class weight vào vector. Bộ B giữ std_tweet_len_missing, xử lý std null bằng Imputer.
- Chọn đủ 6 siêu tham số, lưu và đọc lại các mô hình trước khi mở bước Test. Kết quả/model dùng thư mục phiên mới và writer không overwrite.
- Mặc định RUN_OFFICIAL=False. Chưa chạy 6 thí nghiệm M4 chính thức và chưa dự đoán/đánh giá Test M4.

**Kiểm thử Train-only cho notebook04: FAIL**. Log: `E:\fake-account-detection\results\migration\20261108_224907\notebook04_smoke_20261108_231148.log`.

```json
{
  "status": "FAIL",
  "result_dir": "E:\\fake-account-detection\\results\\smoke_M4\\20261108_231222_6ca8161b",
  "logfile": "E:\\fake-account-detection\\results\\smoke_M4\\20261108_231222_6ca8161b\\smoke.log",
  "scope": "M4_REAL_TRAIN_ONLY_NO_TEST_EVALUATION",
  "errors": [
    "Py4JJavaError: An error occurred while calling o4207.save."
  ],
  "input_digest": "ed631bade7d9850bed8de2e96a9e0d5a77c28131e59f4e6fbf6cf7f48a7ae5f2",
  "started_at": "2026-11-08T23:12:22+07:00",
  "rows": 600,
  "groups": {
    "social_spambots_3": 100,
    "traditional_spambots_1": 100,
    "fake_followers": 100,
    "genuine_accounts": 100,
    "social_spambots_1": 100,
    "social_spambots_2": 100
  },
  "std_tweet_len_null": 24,
  "labels": {
    "1": 500,
    "0": 100
  },
  "original_null_and_flag_preserved": true,
  "train_time_s": 34.18993359999968,
  "vectors": {
    "rows": 600,
    "min_size": 20,
    "max_size": 20,
    "invalid_vectors": 0
  },
  "finished_at": "2026-11-08T23:13:02+07:00"
}
```

Chưa đủ điều kiện bật huấn luyện chính thức. Cần xử lý lỗi thực tế và chạy lại smoke tới PASS:

- `26/11/08 23:11:55 WARN Shell: Did not find winutils.exe: java.io.FileNotFoundException: Could not locate Hadoop executable: C:\hadoop\bin\winutils.exe -see https://wiki.apache.org/hadoop/WindowsProblems`
- `26/11/08 23:13:02 ERROR Instrumentation: java.lang.RuntimeException: java.io.FileNotFoundException: Could not locate Hadoop executable: C:\hadoop\bin\winutils.exe -see https://wiki.apache.org/hadoop/WindowsProblems`
- `Caused by: java.io.FileNotFoundException: Could not locate Hadoop executable: C:\hadoop\bin\winutils.exe -see https://wiki.apache.org/hadoop/WindowsProblems`
- `: java.lang.RuntimeException: java.io.FileNotFoundException: Could not locate Hadoop executable: C:\hadoop\bin\winutils.exe -see https://wiki.apache.org/hadoop/WindowsProblems`
- `NOTEBOOK04 TRAIN-ONLY SMOKE: {"status": "FAIL", "result_dir": "E:\\fake-account-detection\\results\\smoke_M4\\20261108_231222_6ca8161b", "logfile": "E:\\fake-account-detection\\results\\smoke_M4\\20261108_231222_6ca8161b\\smoke.log", "scope": "M4_REAL_TRAIN_ONLY_NO_TEST_EVALUATION", "errors": ["Py4JJavaError: An error occurred while calling o4207.save.\n: java.lang.RuntimeException: java.io.FileNo`

Lỗi gốc đã xác nhận: thiếu `C:\hadoop\bin\winutils.exe` ở bước `PipelineModel.write().save(...)`. Các JAR đang dùng Hadoop **3.3.4**. Cần cấu hình bộ Hadoop native Windows phù hợp, gồm winutils.exe và hadoop.dll, với HADOOP_HOME trỏ tới thư mục cha của bin, rồi khởi động lại Python/Spark.

Tài liệu nền tảng: [Apache Hadoop — WindowsProblems](https://cwiki.apache.org/confluence/spaces/HADOOP2/pages/120730292/WindowsProblems). Hadoop trên Windows cần native helpers cả khi làm việc với file://. Phiên này chưa cài thêm binary Hadoop.

Sau khi sửa môi trường, chạy lại trong repo mới:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_notebook04.py
```

Chỉ bật RUN_OFFICIAL=True sau khi kiểm thử này PASS, bao gồm cả lưu–tải và đối chiếu dự đoán. Giữ cặp CSV hiện có; không chia lại M4 để xử lý lỗi môi trường.

## Trạng thái Git và việc tiếp theo

Các file TV2 đang chưa stage trên nhánh riêng. Xem diff/code trước khi chuẩn bị commit; không commit trực tiếp main, không tự push.

Các báo cáo/clone guide đã sao chép là lịch sử từ thư mục cũ; báo cáo này ghi nhận trạng thái chuyển repo hiện tại.
