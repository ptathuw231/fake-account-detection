# fake-account-detection

**Đề tài 19 – Fake account detection in social networks**

Môn Introduction to Big Data – GV: TS. Bùi Thanh Hùng – Trường Đại học Công nghiệp TP.HCM

Phân loại tài khoản Twitter **thật / giả** (bot, spambot, fake follower) trên bộ dữ liệu **Cresci-2017** bằng **PySpark**.
Thí nghiệm chính so sánh hai bộ đặc trưng trên cùng một tập tài khoản:

- **Bộ A** – 12 đặc trưng hồ sơ (số tweet, followers, friends, lượt thích, mô tả, tên…)
- **Bộ B** – bộ A + 8 đặc trưng hành vi tính từ khoảng 6,6 triệu tweet (độ dài tweet, tỉ lệ retweet, link, hashtag, mention, trùng lặp…)

Mô hình: Logistic Regression, Decision Tree, Random Forest (Spark MLlib).

## Xem nhanh

- **Kết quả chạy đã lưu sẵn trong notebook:** mở các file `notebooks/00`–`04` ngay trên GitHub là thấy từng ô và kết quả, không cần chạy.
- **Chạy lại trên máy (không cần dữ liệu gốc 444 MB):** làm mục *Cài đặt*, tải gói ở mục *Dữ liệu*, rồi chạy `notebooks/00_test_spark.ipynb`, `notebooks/04_cross_validation.ipynb` (Run All) và trang demo (mục *Chạy demo*).
- Notebook `01`, `02` cần dữ liệu gốc Cresci-2017 (xem mục *Dữ liệu*).
- Notebook `03` là bản chạy thử (DRAFT) trên dữ liệu mẫu `data/M2`, `data/M3` dùng nội bộ khi bàn giao giữa hai thành viên, không có trong gói dữ liệu, nên **chỉ cần xem kết quả đã lưu sẵn** trong notebook. Kết quả chính thức nằm ở notebook `04` và trang demo. Muốn chạy lại notebook `03`: chạy notebook `02` (cần dữ liệu gốc), rồi chép `data/processed/features_A_sample.parquet` vào `data/M2/` và `data/processed/features_A_v1.parquet` vào `data/M3/`.

## Thành viên

| Thành viên | MSSV | Phụ trách |
|---|---|---|
| Phạm Thị Anh Thư | 23643081 | TV1 – dữ liệu, làm sạch, EDA, đặc trưng bộ A và B |
| Võ Khương Duy | 23646941 | TV2 – mô hình, đánh giá, demo |

**Ký hiệu dùng trong repo:** TV1, TV2 là thành viên 1, 2 theo bảng trên. M1–M5 là các mốc bàn giao giữa hai thành viên, tên thư mục `data/M4`, `models/M4`… lấy theo mốc này:

| Mốc | Nội dung |
|---|---|
| M1 | Kiểm tra dữ liệu gốc, `hop_dong_du_lieu.txt` (tên cột, khoá, đặc trưng) |
| M2 | Bộ A mẫu 1.438 tài khoản, để TV2 chạy thử code |
| M3 | Bộ A đầy đủ 14.368 tài khoản, chưa lọc theo tweet (chạy thử) |
| M4 | **Bộ dữ liệu chính thức**: 10.197 tài khoản có tweet, bộ A và B, dùng cho 6 thí nghiệm |
| M5 | Bàn giao mô hình, kết quả và demo |

## Cấu trúc thư mục

```
fake-account-detection/
├── config.py               # đường dẫn dùng chung, SEED = 42
├── requirements.txt        # thư viện Python
├── requirements_m5_snapshot.txt # phiên bản thư viện đầy đủ lúc TV2 huấn luyện chính thức
├── hop_dong_du_lieu.txt    # tên cột, khoá, danh sách đặc trưng, cột cấm dùng
├── kiem_tra_du_lieu.py     # kiểm tra dữ liệu gốc (số dòng, tên cột)
├── ket_qua_kiem_tra.txt    # kết quả của kiem_tra_du_lieu.py
├── predict_test.py         # dự đoán từ file CSV bằng RF_B đã lưu
├── src/
│   ├── spark_session.py    # hàm get_spark() tạo phiên Spark
│   ├── splits.py           # chia Train/Test phân tầng theo nhóm, seed 42
│   ├── models.py           # pipeline + lưới tham số LR / DT / RF
│   ├── evaluate.py         # các độ đo, ma trận nhầm lẫn
│   ├── official_training.py# phiên huấn luyện chính thức M4
│   ├── inference.py        # tải RF_B đã lưu để dự đoán
│   └── handover_integrity.py # kiểm tra SHA-256 gói bàn giao
├── notebooks/
│   ├── 00_test_spark.ipynb
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing_features.ipynb
│   ├── 03_train_models.ipynb
│   ├── 04_cross_validation.ipynb
│   └── history/            # bản lưu notebook 04 của phiên chính thức
├── demo/                   # DEMO CHÍNH – trang web Streamlit (xem mục Chạy demo)
├── app/                    # hàm chỉ đọc kết quả M4 chính thức (notebook 04, mục 8 dùng)
├── scripts/                # script chạy huấn luyện, kiểm tra
├── reports/                # nhật ký, báo cáo kiểm thử từng bước của TV2
├── data/                   # KHÔNG có trên GitHub (xem mục Dữ liệu)
│   ├── raw/                #   dữ liệu gốc Cresci-2017
│   ├── processed/          #   dữ liệu đã xử lý, train_ids.csv / test_ids.csv
│   └── M4/                 #   bộ A, B dùng huấn luyện chính thức
├── results/                # results/M4/<run>/: results.csv, hình kết quả; results/figures/: hình EDA
└── models/                 # 6 mô hình đã huấn luyện (M4)
```

`data/`, `results/`, `models/`, `.venv/` và các file `*.csv`, `*.parquet`, `*.zip` được chặn bằng `.gitignore`.

## Cài đặt (Windows)

**Yêu cầu:** Python 3.11, Java 17, Git. Máy dùng khi làm đề tài: Windows 11, RAM 16 GB.

1. **Java 17** – cài JDK 17, tạo biến môi trường `JAVA_HOME` trỏ tới thư mục JDK.
2. **Hadoop cho Windows** – tải `winutils.exe` và `hadoop.dll` (thư mục `hadoop-3.3.x/bin` tại https://github.com/cdarlint/winutils) vào `C:\hadoop\bin`, tạo biến `HADOOP_HOME = C:\hadoop` và thêm `C:\hadoop\bin` vào `Path`. (Không cần trên Linux/macOS.)
3. **Lấy code và cài thư viện** (PowerShell):

```powershell
git clone https://github.com/ptathuw231/fake-account-detection.git
cd fake-account-detection
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt --no-cache-dir
```

Phiên bản chính: `pyspark==3.5.3`, `pandas<3` (pandas 3 chưa tương thích tốt với PySpark 3.5). Nếu gặp lỗi phiên bản thư viện, cài đúng bản đã dùng: `pip install -r requirements_m5_snapshot.txt`.

Nếu lệnh `Activate.ps1` báo lỗi *running scripts is disabled*, chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại (chỉ có tác dụng trong cửa sổ PowerShell đang mở).

Lấy code bằng `git clone` như trên (không dùng *Download ZIP*): notebook 04 kiểm tra đúng repository gốc qua thư mục `.git`. Môi trường ảo phải tên `.venv` và nằm ở thư mục gốc repo.

4. Mở thư mục repo bằng VS Code, chọn kernel **.venv (Python 3.11)** cho các notebook.

## Dữ liệu

**Nguồn:** Cresci-2017, tải tại Bot Repository – https://botometer.osome.iu.edu/bot-repository/datasets.html (file `cresci-2017.csv.zip`, khoảng 444 MB).
Dữ liệu do IIT-CNR (Ý) phát hành, **chỉ dùng cho nghiên cứu, không được phát tán lại**, nên không đưa lên GitHub.

1. Đặt `cresci-2017.csv.zip` vào `data/raw/` và giải nén.
2. Giải nén tiếp các file zip của từng nhóm bên trong `datasets_full.csv`, sao cho có đường dẫn dạng:

```
data/raw/cresci-2017.csv/datasets_full.csv/<tên nhóm>.csv/users.csv
data/raw/cresci-2017.csv/datasets_full.csv/<tên nhóm>.csv/tweets.csv
```

3. Kiểm tra: `python kiem_tra_du_lieu.py` → phải tìm thấy **18 file CSV**, kết quả ghi vào `ket_qua_kiem_tra.txt`.

**Dữ liệu đã xử lý, mô hình và kết quả** (không cần xử lý lại tweet hay huấn luyện lại): tải gói **[Du_lieu_va_mo_hinh_Project19.zip](https://drive.google.com/file/d/1EjiImgGQO2EQub552rv4un-P94MLKvkG/view?usp=drive_link)** (khoảng 5 MB) và **giải nén vào thư mục gốc repo**. Ở thư mục gốc repo, chạy (sửa đường dẫn tới file zip vừa tải):

```powershell
Expand-Archive "$env:USERPROFILE\Downloads\Du_lieu_va_mo_hinh_Project19.zip" -DestinationPath . -Force
```

Giải nén đúng thì có thư mục `fake-account-detection\models\M4\20261109_111834_1dc92972\`. Nếu dùng *Extract All* của Windows, nhớ xoá phần tên thư mục mà Windows tự thêm vào cuối đường dẫn, nếu không các thư mục sẽ bị lồng thêm một cấp và demo báo thiếu mô hình. Gói gồm:

- `data/processed/` – `users_clean`, `features_A_final`, `features_B_final`, `accounts_final.csv`, `train_ids.csv`, `test_ids.csv`
- `data/M4/` – bộ A, B dùng cho huấn luyện chính thức
- `models/M4/20261109_111834_1dc92972/` – 6 mô hình đã huấn luyện
- `results/` – `M4/20261109_111834_1dc92972/results.csv`, hình kết quả
- `HANDOVER_M5_MANIFEST.json` – mã SHA-256 để kiểm tra file không bị thay đổi

Gói này chỉ chứa đặc trưng đã tổng hợp theo tài khoản, không chứa dữ liệu gốc Cresci-2017.

Chạy lại notebook 01, 02 sẽ ghi đè `data/processed/`; khi đó muốn kiểm tra SHA-256 trong demo thì giải nén lại gói.

## Thứ tự chạy

| Bước | File | Làm gì | Kết quả |
|---|---|---|---|
| 0 | `notebooks/00_test_spark.ipynb` | Kiểm tra Spark chạy và ghi được parquet | In “Ghi parquet OK” |
| 1 | `kiem_tra_du_lieu.py` | Kiểm tra dữ liệu gốc | `ket_qua_kiem_tra.txt` |
| 2 | `notebooks/01_eda.ipynb` | Đọc 9 nhóm, gán nhãn, làm sạch, kiểm tra khoá `id`, EDA | `users_clean.parquet` (14.368 tài khoản), `results/figures/EDA_*.png` |
| 3 | `notebooks/02_preprocessing_features.ipynb` | Tạo bộ A; đọc, khử trùng 6.637.615 tweet; tạo bộ B; chốt tập tài khoản có tweet | `accounts_final.csv` (10.197 tài khoản: 1.083 thật / 9.114 giả), `features_A_final.parquet` (12 đặc trưng), `features_B_final.parquet` (20 đặc trưng) |
| 4 | `notebooks/03_train_models.ipynb`, `notebooks/04_cross_validation.ipynb` | TV2: chạy thử M2/M3; dùng Train/Test M4 đã khóa, phân tầng theo group, seed 42; huấn luyện LR/DT/RF trên bộ A/B với CrossValidator 3-fold, chọn theo F1_fake | Train 8.157, Test 2.040; hoàn thành 6 thí nghiệm, lưu `results.csv` và 6 PipelineModel; chọn RF_B (50 cây, maxDepth=10). Hai notebook đã có Markdown và output thực tế |
| 5 | `predict_test.py`, `src/inference.py`, `demo/` | Tải RF_B đã lưu (không huấn luyện lại) để dự đoán từ CSV; trang demo Streamlit 6 tab | Dự đoán từng tài khoản, chạy cả 2.040 tài khoản Test (210 / 7 / 9 / 1.814), xác minh SHA-256 khớp gói bàn giao |

Mở từng notebook và chạy **Run All** theo thứ tự. Notebook 02 đọc khoảng 2,2 GB tweet nên mất vài phút. Notebook 03 không cần chạy lại (xem mục *Xem nhanh*). Đã kiểm tra trên máy mới (clone + gói dữ liệu, không có dữ liệu gốc): notebook 00, 04, `predict_test.py` và demo chạy đúng, demo ra ma trận 210 / 7 / 9 / 1.814.

## Chạy demo

Demo chính nằm trong thư mục `demo/`, dùng **mô hình RF_B chính thức** (không huấn luyện lại). Trước tiên tải và giải nén gói [Du_lieu_va_mo_hinh_Project19.zip](https://drive.google.com/file/d/1EjiImgGQO2EQub552rv4un-P94MLKvkG/view?usp=drive_link) vào thư mục gốc repo (xem mục Dữ liệu). Ở thư mục gốc repo, chạy:

```powershell
.\demo\chay_demo.bat
```

Trên Linux/macOS (hoặc không dùng file `.bat`): kích hoạt `.venv` rồi chạy `streamlit run demo/app.py`, mở trình duyệt tại http://localhost:8501.

Trang demo gồm 6 tab: Phân tích tài khoản (chọn tài khoản mẫu hoặc tự nhập 20 đặc trưng, đồng hồ xác suất, giải thích “vì sao”), Phân tích hàng loạt (chạy cả tập Test bằng Spark hoặc tải CSV, ngưỡng kết luận, lọc / tìm ID / tải kết quả), Dữ liệu (EDA), Kết quả mô hình (bảng 6 mô hình, ROC, mức quan trọng đặc trưng, kiểm tra SHA-256), Quy trình, Giới thiệu. Chi tiết trong `demo/README.md`.

Dự đoán từ file CSV không cần giao diện: lấy file mẫu bằng nút *Tải CSV mẫu* ở tab Phân tích hàng loạt, rồi chạy

```powershell
.venv\Scripts\python.exe predict_test.py --input mau_12_tai_khoan.csv
```

Kết quả ghi vào `results/demo/<thời điểm>/predictions.csv`.

## Các quyết định chính về dữ liệu

- Nhãn theo nhóm: `genuine_accounts` = 0 (thật), 8 nhóm còn lại = 1 (giả). Khoá tài khoản = `id` (không trùng giữa các nhóm).
- 3 nhóm `traditional_spambots_2/3/4` không có tweet → không dùng trong thí nghiệm chính.
- Chỉ giữ tài khoản có tweet để bộ A và bộ B dùng **cùng một tập** tài khoản.
- Không dùng tuổi tài khoản, số tweet thu được và các cột thời điểm thu thập để tránh rò rỉ thông tin về cách thu thập từng nhóm. Danh sách cột cấm dùng ghi trong `hop_dong_du_lieu.txt`.

## Kết quả

Kết quả chính thức thuộc phiên `20261109_111834_1dc92972`, sử dụng 10.197 tài khoản: 8.157 Train và 2.040 Test. Bộ A gồm 12 đặc trưng, bộ B gồm 20 đặc trưng.

Các chỉ số dưới đây được đánh giá trên Test đã khóa. Precision_fake, Recall_fake và F1_fake tính cho lớp tài khoản giả (`label=1`).

| Thí nghiệm | Accuracy (%) | Precision_fake (%) | Recall_fake (%) | F1_fake (%) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LR_A | 96,52 | 98,61 | 97,48 | 98,04 | 0,982993 |
| DT_A | 98,82 | 100,00 | 98,68 | 99,34 | 0,981440 |
| RF_A | 99,17 | 99,67 | 99,40 | 99,53 | 0,998370 |
| LR_B | 95,88 | 99,54 | 95,83 | 97,65 | 0,986827 |
| DT_B | 98,73 | 99,94 | 98,63 | 99,28 | 0,981732 |
| **RF_B** | **99,22** | **99,62** | **99,51** | **99,56** | **0,998615** |

**Mô hình chính: Random Forest trên bộ B (RF_B), 50 cây, maxDepth=10.** Mô hình được lựa chọn theo CV F1_fake trên Train trước khi đánh giá Test, không chọn theo kết quả Test.

Notebook 03 chứa kết quả M2/M3 **DRAFT**, không dùng cho báo cáo chính thức. Notebook 04 giữ `RUN_OFFICIAL=False`, chạy kiểm tra/smoke trên Train và trình bày lại artifact M4 đã lưu; không huấn luyện lại sáu mô hình hoặc đánh giá Test thêm lần nữa.

Các biểu đồ dưới đây cũng có trong `demo/figures_tv2/` và trong gói dữ liệu ở mục Dữ liệu. Toàn bộ hình kết quả trong báo cáo có thể vẽ lại bằng `demo/ve_hinh_tv2.py` và `demo/ve_hinh_bao_cao.py` (xem `demo/README.md`).

### So sánh CV F1_fake giữa A và B

<img width="1360" height="850" alt="cv_f1_A_vs_B" src="https://github.com/user-attachments/assets/e6e29094-9706-4204-9754-8643320dcafd" />


### So sánh các chỉ số trên Test

<img width="2550" height="1360" alt="test_metrics_A_vs_B" src="https://github.com/user-attachments/assets/e66ad335-6f6e-4b2e-9e02-0033cc68f3a0" />


### Confusion matrix của RF_B

<img width="928" height="768" alt="RF_B_confusion" src="https://github.com/user-attachments/assets/f9fc2267-d57b-4c12-b665-b6d55321fc32" />

## Tài liệu tham khảo dữ liệu

- S. Cresci, R. Di Pietro, M. Petrocchi, A. Spognardi, M. Tesconi. *The paradigm-shift of social spambots: Evidence, theories, and tools for the arms race.* WWW '17 Companion, 2017, pp. 963–972.
