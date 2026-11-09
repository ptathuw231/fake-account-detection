# Kiểm tra bàn giao M2, M3, M4 — TV2

Thời điểm: 2026-11-02T18:46:17+07:00 (Asia/Saigon).

Phạm vi: chỉ chuẩn bị, đọc và kiểm tra dữ liệu; không huấn luyện mô hình chính thức, không sửa code TV1.

## 1. Tài liệu và tiêu chí

Đã đọc `hop_dong_du_lieu.txt`, `ket_qua_kiem_tra.txt`, `config.py`, `kiem_tra_du_lieu.py`, `src/spark_session.py`, `scripts/check_processed_data.py` và toàn bộ 3 notebook `00_test_spark`, `01_eda`, `02_preprocessing_features`.

- Hợp đồng hiện hành chốt A = **12 đặc trưng**, B = **20 đặc trưng**. Cộng `id/group/label`: **A 15 cột tổng, B 23 cột tổng**; CSV có 3 cột.
- `id` là string; profile/behavior là double; nhãn 0/1. CSV được đọc string để giữ nguyên ID, nhãn được đối chiếu giá trị trước khi ép double trong phép thử.
- Profile không được thiếu. B chỉ cho phép null ở `std_tweet_len`, phải khớp `std_tweet_len_missing=1`.
- M2: 1.438 dòng, 375 thật/1.063 giả. M3: 14.368 dòng, đủ 9 nhóm; **bản nháp chưa lọc theo tweet, không dùng báo cáo chính thức**.
- M4: 10.197 ID duy nhất/bộ, 1.083 thật/9.114 giả, cùng ID giữa CSV/A/B, 6 nhóm có tweet.
- `ket_qua_kiem_tra.txt` là thống kê raw trên máy D:, không thay thế kết quả kiểm tra các file bàn giao hiện tại. Notebook không lưu output cũ.
- Không chạy các cell ghi `.mode('overwrite')`. Không import `config.py` để tránh tạo thêm thư mục ngoài phạm vi; giữ nguyên `config.PROCESSED=data/processed`.

Môi trường chạy thực tế: `Python 3.11.9 (E:\fake-account-detection-main\.venv\Scripts\python.exe); Spark 3.5.3; Java 17.0.20.1`.

## 2. File đã kiểm tra và bố trí thư mục

```text
data/
├── M2/features_A_sample.parquet/
├── M3/features_A_v1.parquet/
├── M4/
│   ├── accounts_final.csv
│   ├── features_A_final.parquet/
│   └── features_B_final.parquet/
└── processed/  (giữ nguyên dữ liệu đã chuẩn bị trước)
```

Sơ đồ thể hiện vị trí quy định; chỉ những file có trong bảng dưới mới được xác nhận tồn tại. ZIP nguồn không bị thay đổi. Giữ nguyên các sidecar `_SUCCESS`/`.crc`; không có lồng đôi thư mục Parquet.

| Mốc | File nguồn | Đích / trạng thái | SHA-256 nguồn |
|---|---|---|---|
| M2 | `C:\Users\HP\Downloads\features_A_sample.parquet.zip` | `data/M2/features_A_sample.parquet` (20 file kể cả sidecar) | `743e58cffc112077c43fea87f770130b66e20150690850cde644e24ff37026a5` |
| M3 | `C:\Users\HP\Downloads\features_A_v1.parquet.zip` | `data/M3/features_A_v1.parquet` (20 file kể cả sidecar) | `66afbd20f3cd6b4e52dd7d20b2f1d6651b9c9bb3edda417e6258453b1b1049f5` |
| M4 | `C:\Users\HP\Downloads\accounts_final.csv` | `data/M4/accounts_final.csv` (1 file kể cả sidecar) | `b19c67d258b75badcc8a5508552f6e617882d6f1652b3f2477fd4fec6995a560` |
| M4 | `C:\Users\HP\Downloads\features_A_final.parquet.zip` | `data/M4/features_A_final.parquet` (4 file kể cả sidecar) | `484dc07b976082f82e535a66fd8146578ef15d4559f618e0208ff81434670af1` |
| M4 | `C:\Users\HP\Downloads\features_B_final.parquet.zip` | `data/M4/features_B_final.parquet` (16 file kể cả sidecar) | `f005f0aae3cf7857be32dd963bbbf48258b1c87ace570e198e2eb11ead8e08fc` |

## 3. Bảng đối chiếu thực tế

| Mốc / bộ | Dòng thực tế / dự kiến | Cột tổng | Đặc trưng | ID duy nhất | label=0 | label=1 | Dòng trùng |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 / features_A_sample.parquet | 1438 / 1438 | 15 | 12 | 1438 | 375 | 1063 | 0 |
| M3 / features_A_v1.parquet | 14368 / 14368 | 15 | 12 | 14368 | 3474 | 10894 | 0 |
| M4 / accounts_final.csv | 10197 / 10197 | 3 | 0 | 10197 | 1083 | 9114 | 0 |
| M4 / features_A_final.parquet | 10197 / 10197 | 15 | 12 | 10197 | 1083 | 9114 | 0 |
| M4 / features_B_final.parquet | 10197 / 10197 | 23 | 20 | 10197 | 1083 | 9114 | 0 |

## 4.1 M2: PASS

Chỉ dùng chạy thử preprocessing và VectorAssembler; không huấn luyện mô hình chính thức.

- **PASS** — features_A_sample.parquet.zip: chuẩn bị: CRC/hash khớp, không ghi đè nội dung khác, giữ nguyên nguồn
- **PASS** — Môi trường: Python 3.11.9 (E:\fake-account-detection-main\.venv\Scripts\python.exe); Spark 3.5.3; Java 17.0.20.1
- **PASS** — features_A_sample.parquet: đọc toàn bộ: 1438 dòng; 15 cột; 9 file dữ liệu
- **PASS** — features_A_sample.parquet: số dòng: thực tế=1438, hợp đồng=1438
- **PASS** — features_A_sample.parquet: tên/số cột: 12 đặc trưng + 3 cột metadata; thiếu=[]; thừa=[]
- **PASS** — features_A_sample.parquet: id duy nhất: ID duy nhất hợp lệ=1438; số dòng=1438
- **PASS** — features_A_sample.parquet: dòng trùng: 0 dòng trùng hoàn toàn
- **PASS** — features_A_sample.parquet: kiểu dữ liệu: id/group=string; label dạng số trong Parquet (giá trị 0/1 xét riêng), string khi đọc CSV; đặc trưng=double
- **PASS** — features_A_sample.parquet: null/NaN/infinity: bất hợp lệ={}; std_tweet_len null được xét riêng
- **PASS** — features_A_sample.parquet: nhãn: thực tế={'0': 375, '1': 1063}; dự kiến={'0': 375, '1': 1063}
- **PASS** — features_A_sample.parquet: nhóm: 9 nhóm; sample chỉ cần nhóm hợp lệ trong 9 nhóm
- **PASS** — features_A_sample.parquet: group → label: 0 dòng sai quy tắc genuine=0, nhóm khác=1
- **PASS** — features_A_sample.parquet: preprocessing + VectorAssembler: 1438 vector; kích thước=12..12; vector lỗi=0; không có id/group/label
- **PASS** — Toàn vẹn dữ liệu/code TV1: SHA-256 97 file nguồn/dữ liệu/tài liệu/code TV1 không đổi
- **PASS** — Gitignore dữ liệu: .gitignore có data/, bao phủ toàn bộ M2/M3/M4 và processed; không đẩy dữ liệu lên GitHub; thư mục hiện chưa có .git

### features_A_sample.parquet: schema và chất lượng từng cột

Đã đọc 9 file dữ liệu. Phân bố nhóm: `{'traditional_spambots_1': 114, 'genuine_accounts': 375, 'fake_followers': 296, 'social_spambots_2': 338, 'traditional_spambots_4': 134, 'traditional_spambots_3': 43, 'social_spambots_3': 39, 'traditional_spambots_2': 10, 'social_spambots_1': 89}`.

| Cột | Kiểu Spark | Null | NaN | ±∞ | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| id | string | 0 | 0 | 0 | — | — |
| group | string | 0 | 0 | 0 | — | — |
| label | int | 0 | 0 | 0 | — | — |
| statuses_count | double | 0 | 0 | 0 | 0.0 | 367191.0 |
| followers_count | double | 0 | 0 | 0 | 0.0 | 114727.0 |
| friends_count | double | 0 | 0 | 0 | 0.0 | 35095.0 |
| favourites_count | double | 0 | 0 | 0 | 0.0 | 185467.0 |
| listed_count | double | 0 | 0 | 0 | 0.0 | 2825.0 |
| follower_friend_ratio | double | 0 | 0 | 0 | 0.0 | 112.5 |
| has_description | double | 0 | 0 | 0 | 0.0 | 1.0 |
| description_len | double | 0 | 0 | 0 | 0.0 | 216.0 |
| has_url | double | 0 | 0 | 0 | 0.0 | 1.0 |
| screen_name_len | double | 0 | 0 | 0 | 5.0 | 15.0 |
| digits_in_name | double | 0 | 0 | 0 | 0.0 | 8.0 |
| default_profile_image | double | 0 | 0 | 0 | 0.0 | 1.0 |

VectorAssembler thực chạy trên **1438 dòng**, kích thước **12–12**, vector không hữu hạn: **0**.
`inputCols = ['statuses_count', 'followers_count', 'friends_count', 'favourites_count', 'listed_count', 'follower_friend_ratio', 'has_description', 'description_len', 'has_url', 'screen_name_len', 'digits_in_name', 'default_profile_image']`.

Chẩn đoán bổ sung (không bổ sung tiêu chí FAIL hoặc ngưỡng outlier vào hợp đồng):
- Không phát hiện số âm, cờ ngoài 0/1, tỷ lệ hành vi ngoài [0,1], chữ số nhiều hơn độ dài tên hoặc tỷ lệ follower/friend lệch công thức notebook.

## 4.2 M3: PASS

**Đây là bản nháp đủ 9 nhóm, chưa lọc theo tweet; chỉ dùng chạy nháp mô hình A, tuyệt đối không dùng báo cáo kết quả chính thức.**

- **PASS** — features_A_v1.parquet.zip: chuẩn bị: CRC/hash khớp, không ghi đè nội dung khác, giữ nguyên nguồn
- **PASS** — Môi trường: Python 3.11.9 (E:\fake-account-detection-main\.venv\Scripts\python.exe); Spark 3.5.3; Java 17.0.20.1
- **PASS** — features_A_v1.parquet: đọc toàn bộ: 14368 dòng; 15 cột; 9 file dữ liệu
- **PASS** — features_A_v1.parquet: số dòng: thực tế=14368, hợp đồng=14368
- **PASS** — features_A_v1.parquet: tên/số cột: 12 đặc trưng + 3 cột metadata; thiếu=[]; thừa=[]
- **PASS** — features_A_v1.parquet: id duy nhất: ID duy nhất hợp lệ=14368; số dòng=14368
- **PASS** — features_A_v1.parquet: dòng trùng: 0 dòng trùng hoàn toàn
- **PASS** — features_A_v1.parquet: kiểu dữ liệu: id/group=string; label dạng số trong Parquet (giá trị 0/1 xét riêng), string khi đọc CSV; đặc trưng=double
- **PASS** — features_A_v1.parquet: null/NaN/infinity: bất hợp lệ={}; std_tweet_len null được xét riêng
- **PASS** — features_A_v1.parquet: nhãn: thực tế={'0': 3474, '1': 10894}; dự kiến=chỉ 0/1
- **PASS** — features_A_v1.parquet: nhóm: 9 nhóm; yêu cầu đủ 9 nhóm
- **PASS** — features_A_v1.parquet: group → label: 0 dòng sai quy tắc genuine=0, nhóm khác=1
- **PASS** — features_A_v1.parquet: preprocessing + VectorAssembler: 14368 vector; kích thước=12..12; vector lỗi=0; không có id/group/label
- **PASS** — Toàn vẹn dữ liệu/code TV1: SHA-256 97 file nguồn/dữ liệu/tài liệu/code TV1 không đổi
- **PASS** — Gitignore dữ liệu: .gitignore có data/, bao phủ toàn bộ M2/M3/M4 và processed; không đẩy dữ liệu lên GitHub; thư mục hiện chưa có .git

### features_A_v1.parquet: schema và chất lượng từng cột

Đã đọc 9 file dữ liệu. Phân bố nhóm: `{'traditional_spambots_1': 1000, 'genuine_accounts': 3474, 'fake_followers': 3351, 'social_spambots_2': 3457, 'social_spambots_1': 991, 'social_spambots_3': 464, 'traditional_spambots_3': 403, 'traditional_spambots_2': 100, 'traditional_spambots_4': 1128}`.

| Cột | Kiểu Spark | Null | NaN | ±∞ | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| id | string | 0 | 0 | 0 | — | — |
| group | string | 0 | 0 | 0 | — | — |
| label | int | 0 | 0 | 0 | — | — |
| statuses_count | double | 0 | 0 | 0 | 0.0 | 399555.0 |
| followers_count | double | 0 | 0 | 0 | 0.0 | 2991573.0 |
| friends_count | double | 0 | 0 | 0 | 0.0 | 211890.0 |
| favourites_count | double | 0 | 0 | 0 | 0.0 | 313954.0 |
| listed_count | double | 0 | 0 | 0 | 0.0 | 24348.0 |
| follower_friend_ratio | double | 0 | 0 | 0 | 0.0 | 3595.75 |
| has_description | double | 0 | 0 | 0 | 0.0 | 1.0 |
| description_len | double | 0 | 0 | 0 | 0.0 | 298.0 |
| has_url | double | 0 | 0 | 0 | 0.0 | 1.0 |
| screen_name_len | double | 0 | 0 | 0 | 3.0 | 15.0 |
| digits_in_name | double | 0 | 0 | 0 | 0.0 | 13.0 |
| default_profile_image | double | 0 | 0 | 0 | 0.0 | 1.0 |

VectorAssembler thực chạy trên **14368 dòng**, kích thước **12–12**, vector không hữu hạn: **0**.
`inputCols = ['statuses_count', 'followers_count', 'friends_count', 'favourites_count', 'listed_count', 'follower_friend_ratio', 'has_description', 'description_len', 'has_url', 'screen_name_len', 'digits_in_name', 'default_profile_image']`.

Chẩn đoán bổ sung (không bổ sung tiêu chí FAIL hoặc ngưỡng outlier vào hợp đồng):
- Không phát hiện số âm, cờ ngoài 0/1, tỷ lệ hành vi ngoài [0,1], chữ số nhiều hơn độ dài tên hoặc tỷ lệ follower/friend lệch công thức notebook.

## 4.3 M4: PASS

- **PASS** — accounts_final.csv: chuẩn bị: CRC/hash khớp, không ghi đè nội dung khác, giữ nguyên nguồn
- **PASS** — features_A_final.parquet.zip: chuẩn bị: CRC/hash khớp, không ghi đè nội dung khác, giữ nguyên nguồn
- **PASS** — features_B_final.parquet.zip: chuẩn bị: CRC/hash khớp, không ghi đè nội dung khác, giữ nguyên nguồn
- **PASS** — Môi trường: Python 3.11.9 (E:\fake-account-detection-main\.venv\Scripts\python.exe); Spark 3.5.3; Java 17.0.20.1
- **PASS** — accounts_final.csv: đọc toàn bộ: 10197 dòng; 3 cột; 1 file dữ liệu
- **PASS** — accounts_final.csv: số dòng: thực tế=10197, hợp đồng=10197
- **PASS** — accounts_final.csv: tên/số cột: 0 đặc trưng + 3 cột metadata; thiếu=[]; thừa=[]
- **PASS** — accounts_final.csv: id duy nhất: ID duy nhất hợp lệ=10197; số dòng=10197
- **PASS** — accounts_final.csv: dòng trùng: 0 dòng trùng hoàn toàn
- **PASS** — accounts_final.csv: kiểu dữ liệu: id/group=string; label dạng số trong Parquet (giá trị 0/1 xét riêng), string khi đọc CSV; đặc trưng=double
- **PASS** — accounts_final.csv: null/NaN/infinity: bất hợp lệ={}; std_tweet_len null được xét riêng
- **PASS** — accounts_final.csv: nhãn: thực tế={'0': 1083, '1': 9114}; dự kiến={'0': 1083, '1': 9114}
- **PASS** — accounts_final.csv: nhóm: 6 nhóm; yêu cầu đủ 6 nhóm
- **PASS** — accounts_final.csv: group → label: 0 dòng sai quy tắc genuine=0, nhóm khác=1
- **PASS** — features_A_final.parquet: đọc toàn bộ: 10197 dòng; 15 cột; 1 file dữ liệu
- **PASS** — features_A_final.parquet: số dòng: thực tế=10197, hợp đồng=10197
- **PASS** — features_A_final.parquet: tên/số cột: 12 đặc trưng + 3 cột metadata; thiếu=[]; thừa=[]
- **PASS** — features_A_final.parquet: id duy nhất: ID duy nhất hợp lệ=10197; số dòng=10197
- **PASS** — features_A_final.parquet: dòng trùng: 0 dòng trùng hoàn toàn
- **PASS** — features_A_final.parquet: kiểu dữ liệu: id/group=string; label dạng số trong Parquet (giá trị 0/1 xét riêng), string khi đọc CSV; đặc trưng=double
- **PASS** — features_A_final.parquet: null/NaN/infinity: bất hợp lệ={}; std_tweet_len null được xét riêng
- **PASS** — features_A_final.parquet: nhãn: thực tế={'0': 1083, '1': 9114}; dự kiến={'0': 1083, '1': 9114}
- **PASS** — features_A_final.parquet: nhóm: 6 nhóm; yêu cầu đủ 6 nhóm
- **PASS** — features_A_final.parquet: group → label: 0 dòng sai quy tắc genuine=0, nhóm khác=1
- **PASS** — features_A_final.parquet: preprocessing + VectorAssembler: 10197 vector; kích thước=12..12; vector lỗi=0; không có id/group/label
- **PASS** — features_B_final.parquet: đọc toàn bộ: 10197 dòng; 23 cột; 7 file dữ liệu
- **PASS** — features_B_final.parquet: số dòng: thực tế=10197, hợp đồng=10197
- **PASS** — features_B_final.parquet: tên/số cột: 20 đặc trưng + 3 cột metadata; thiếu=[]; thừa=[]
- **PASS** — features_B_final.parquet: id duy nhất: ID duy nhất hợp lệ=10197; số dòng=10197
- **PASS** — features_B_final.parquet: dòng trùng: 0 dòng trùng hoàn toàn
- **PASS** — features_B_final.parquet: kiểu dữ liệu: id/group=string; label dạng số trong Parquet (giá trị 0/1 xét riêng), string khi đọc CSV; đặc trưng=double
- **PASS** — features_B_final.parquet: null/NaN/infinity: bất hợp lệ={}; std_tweet_len null được xét riêng
- **PASS** — features_B_final.parquet: nhãn: thực tế={'0': 1083, '1': 9114}; dự kiến={'0': 1083, '1': 9114}
- **PASS** — features_B_final.parquet: nhóm: 6 nhóm; yêu cầu đủ 6 nhóm
- **PASS** — features_B_final.parquet: group → label: 0 dòng sai quy tắc genuine=0, nhóm khác=1
- **PASS** — features_B_final.parquet: cờ thiếu std: std null=363; cờ không khớp=0
- **PASS** — features_B_final.parquet: preprocessing + VectorAssembler: 10197 vector; kích thước=20..20; vector lỗi=0; không có id/group/label
- **PASS** — M4 A ↔ CSV: ID: chung=10197; chỉ bên trái=0; chỉ bên phải=0; yêu cầu=cùng tập ID
- **PASS** — M4 A ↔ CSV: giá trị: số dòng lệch label/group/profile={'label': 0, 'group': 0}
- **PASS** — M4 B ↔ CSV: ID: chung=10197; chỉ bên trái=0; chỉ bên phải=0; yêu cầu=cùng tập ID
- **PASS** — M4 B ↔ CSV: giá trị: số dòng lệch label/group/profile={'label': 0, 'group': 0}
- **PASS** — M4 A ↔ B: ID: chung=10197; chỉ bên trái=0; chỉ bên phải=0; yêu cầu=cùng tập ID
- **PASS** — M4 A ↔ B: giá trị: số dòng lệch label/group/profile={'label': 0, 'group': 0, 'statuses_count': 0, 'followers_count': 0, 'friends_count': 0, 'favourites_count': 0, 'listed_count': 0, 'follower_friend_ratio': 0, 'has_description': 0, 'description_len': 0, 'has_url': 0, 'screen_name_len': 0, 'digits_in_name': 0, 'default_profile_image': 0}
- **PASS** — Toàn vẹn dữ liệu/code TV1: SHA-256 97 file nguồn/dữ liệu/tài liệu/code TV1 không đổi
- **PASS** — Gitignore dữ liệu: .gitignore có data/, bao phủ toàn bộ M2/M3/M4 và processed; không đẩy dữ liệu lên GitHub; thư mục hiện chưa có .git

### accounts_final.csv: schema và chất lượng từng cột

Đã đọc 1 file dữ liệu. Phân bố nhóm: `{'traditional_spambots_1': 1000, 'social_spambots_3': 464, 'fake_followers': 3202, 'genuine_accounts': 1083, 'social_spambots_1': 991, 'social_spambots_2': 3457}`.

| Cột | Kiểu Spark | Null | NaN | ±∞ | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| id | string | 0 | 0 | 0 | — | — |
| group | string | 0 | 0 | 0 | — | — |
| label | string | 0 | 0 | 0 | — | — |

Chẩn đoán bổ sung (không bổ sung tiêu chí FAIL hoặc ngưỡng outlier vào hợp đồng):
- Không áp dụng: CSV chỉ chứa định danh và nhãn, không có cột đặc trưng.

### features_A_final.parquet: schema và chất lượng từng cột

Đã đọc 1 file dữ liệu. Phân bố nhóm: `{'traditional_spambots_1': 1000, 'social_spambots_3': 464, 'fake_followers': 3202, 'genuine_accounts': 1083, 'social_spambots_1': 991, 'social_spambots_2': 3457}`.

| Cột | Kiểu Spark | Null | NaN | ±∞ | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| id | string | 0 | 0 | 0 | — | — |
| group | string | 0 | 0 | 0 | — | — |
| label | int | 0 | 0 | 0 | — | — |
| statuses_count | double | 0 | 0 | 0 | 0.0 | 333504.0 |
| followers_count | double | 0 | 0 | 0 | 0.0 | 986837.0 |
| friends_count | double | 0 | 0 | 0 | 0.0 | 90861.0 |
| favourites_count | double | 0 | 0 | 0 | 0.0 | 185467.0 |
| listed_count | double | 0 | 0 | 0 | 0.0 | 4840.0 |
| follower_friend_ratio | double | 0 | 0 | 0 | 0.0 | 3595.75 |
| has_description | double | 0 | 0 | 0 | 0.0 | 1.0 |
| description_len | double | 0 | 0 | 0 | 0.0 | 298.0 |
| has_url | double | 0 | 0 | 0 | 0.0 | 1.0 |
| screen_name_len | double | 0 | 0 | 0 | 3.0 | 15.0 |
| digits_in_name | double | 0 | 0 | 0 | 0.0 | 13.0 |
| default_profile_image | double | 0 | 0 | 0 | 0.0 | 1.0 |

VectorAssembler thực chạy trên **10197 dòng**, kích thước **12–12**, vector không hữu hạn: **0**.
`inputCols = ['statuses_count', 'followers_count', 'friends_count', 'favourites_count', 'listed_count', 'follower_friend_ratio', 'has_description', 'description_len', 'has_url', 'screen_name_len', 'digits_in_name', 'default_profile_image']`.

Chẩn đoán bổ sung (không bổ sung tiêu chí FAIL hoặc ngưỡng outlier vào hợp đồng):
- Không phát hiện số âm, cờ ngoài 0/1, tỷ lệ hành vi ngoài [0,1], chữ số nhiều hơn độ dài tên hoặc tỷ lệ follower/friend lệch công thức notebook.

### features_B_final.parquet: schema và chất lượng từng cột

Đã đọc 7 file dữ liệu. Phân bố nhóm: `{'social_spambots_3': 464, 'traditional_spambots_1': 1000, 'genuine_accounts': 1083, 'fake_followers': 3202, 'social_spambots_1': 991, 'social_spambots_2': 3457}`.

| Cột | Kiểu Spark | Null | NaN | ±∞ | Min | Max |
|---|---|---:|---:|---:|---:|---:|
| id | string | 0 | 0 | 0 | — | — |
| group | string | 0 | 0 | 0 | — | — |
| label | int | 0 | 0 | 0 | — | — |
| statuses_count | double | 0 | 0 | 0 | 0.0 | 333504.0 |
| followers_count | double | 0 | 0 | 0 | 0.0 | 986837.0 |
| friends_count | double | 0 | 0 | 0 | 0.0 | 90861.0 |
| favourites_count | double | 0 | 0 | 0 | 0.0 | 185467.0 |
| listed_count | double | 0 | 0 | 0 | 0.0 | 4840.0 |
| follower_friend_ratio | double | 0 | 0 | 0 | 0.0 | 3595.75 |
| has_description | double | 0 | 0 | 0 | 0.0 | 1.0 |
| description_len | double | 0 | 0 | 0 | 0.0 | 298.0 |
| has_url | double | 0 | 0 | 0 | 0.0 | 1.0 |
| screen_name_len | double | 0 | 0 | 0 | 3.0 | 15.0 |
| digits_in_name | double | 0 | 0 | 0 | 0.0 | 13.0 |
| default_profile_image | double | 0 | 0 | 0 | 0.0 | 1.0 |
| avg_tweet_len | double | 0 | 0 | 0 | 3.0 | 160.0 |
| std_tweet_len | double | 363 | 0 | 0 | 0.0 | 76.36753236814714 |
| retweet_ratio | double | 0 | 0 | 0 | 0.0 | 1.0 |
| url_ratio | double | 0 | 0 | 0 | 0.0 | 1.0 |
| hashtag_ratio | double | 0 | 0 | 0 | 0.0 | 1.0 |
| mention_ratio | double | 0 | 0 | 0 | 0.0 | 1.0 |
| duplicate_ratio | double | 0 | 0 | 0 | 0.0 | 0.98875 |
| std_tweet_len_missing | double | 0 | 0 | 0 | 0.0 | 1.0 |

VectorAssembler thực chạy trên **10197 dòng**, kích thước **20–20**, vector không hữu hạn: **0**.
`inputCols = ['statuses_count', 'followers_count', 'friends_count', 'favourites_count', 'listed_count', 'follower_friend_ratio', 'has_description', 'description_len', 'has_url', 'screen_name_len', 'digits_in_name', 'default_profile_image', 'avg_tweet_len', 'std_tweet_len', 'retweet_ratio', 'url_ratio', 'hashtag_ratio', 'mention_ratio', 'duplicate_ratio', 'std_tweet_len_missing']`.

B: chỉ trong bản sao DataFrame ở memory, thay null `std_tweet_len` bằng 0 và giữ nguyên cờ thiếu. Đây là quy ước smoke test, chưa phải lựa chọn preprocessing chính thức; không ghi lại dữ liệu, không thêm tài khoản thiếu tweet. Nếu đưa B thô còn null vào VectorAssembler mặc định (`handleInvalid=error`) sẽ cần bước xử lý thiếu trước. Không bỏ dòng để vượt kiểm tra.

Chẩn đoán bổ sung (không bổ sung tiêu chí FAIL hoặc ngưỡng outlier vào hợp đồng):
- Không phát hiện số âm, cờ ngoài 0/1, tỷ lệ hành vi ngoài [0,1], chữ số nhiều hơn độ dài tên hoặc tỷ lệ follower/friend lệch công thức notebook.

## 5. Đối chiếu tên đặc trưng với hợp đồng

`profile_cols` (12): `statuses_count, followers_count, friends_count, favourites_count, listed_count, follower_friend_ratio, has_description, description_len, has_url, screen_name_len, digits_in_name, default_profile_image`.

`behavior_cols` (8): `avg_tweet_len, std_tweet_len, retweet_ratio, url_ratio, hashtag_ratio, mention_ratio, duplicate_ratio, std_tweet_len_missing`.

Assembler dùng đúng whitelist theo hợp đồng; không đưa `id`, `group`, `label`, `n_tweets`, cột test gốc, thời điểm thu thập hoặc chữ nguyên bản vào vector.

## 6. Vấn đề cần TV1 xử lý và giới hạn kiểm tra

- Không phát hiện lỗi bàn giao vi phạm hợp đồng trong các kiểm tra đã hoàn tất; chưa có yêu cầu sửa dữ liệu gửi TV1.
- Chưa có raw tweets trong các file bàn giao: chưa thể tái chứng minh độc lập mỗi ID M4 thực sự có tweet hoặc từng null std có đúng một tweet. Chỉ kiểm tra tập ID/nhóm, tính nhất quán của cờ thiếu và đối chiếu logic notebook; đây là giới hạn bằng chứng, không tự thêm điều kiện FAIL ngoài hợp đồng.
- Không tự coi giá trị cực đại lớn là lỗi; bảng min/max được cung cấp để rà soát, chưa đặt ngưỡng loại ngoại lệ.
- PySpark trên Windows có thể cảnh báo thiếu winutils/native Hadoop và `Access denied` từ taskkill lúc thoát. Script truyền từng file Parquet để tránh lỗi NativeIO khi liệt kê thư mục; trạng thái dữ liệu dựa trên Spark action hoàn tất, không dựa vào cảnh báo.
- Bảo vệ dữ liệu/Git: SHA-256 97 file nguồn/dữ liệu/tài liệu/code TV1 không đổi; .gitignore có data/, bao phủ toàn bộ M2/M3/M4 và processed; không đẩy dữ liệu lên GitHub; thư mục hiện chưa có .git.

## 7. Kết luận

**M4 PASS — đủ điều kiện đầu vào để TV2 triển khai pipeline huấn luyện chính thức theo hợp đồng đã kiểm tra.** B cần xử lý null std trong pipeline và giữ cờ thiếu; chưa huấn luyện, chưa xác nhận hiệu năng hoặc cách chia train/test. M2/M3 vẫn chỉ phục vụ thử code/chạy nháp.

Chạy lại:

```powershell
.\.venv\Scripts\python.exe scripts\verify_m2_m3_m4.py --java-home E:\
```

## 8. Nhật ký thực thi phiên cuối

- Mã thoát script: **0**; M2/M3/M4 đều hoàn tất kiểm tra thực tế bằng Spark.
- Log đầy đủ: [verify_m2_m3_m4_20261102_184615.log](../results/verify_m2_m3_m4_20261102_184615.log).
- Đã quan sát cảnh báo thiếu `C:\hadoop\bin\winutils.exe`, không nạp được native Hadoop và cảnh báo cấu hình thư mục tạm.
- Sau phần tóm tắt, PySpark in `ERROR: Access denied` khi dọn tiến trình Windows lúc thoát; mã thoát vẫn là 0. Không có phép đọc/VectorAssembler nào thất bại trong phiên cuối.
