# Demo – Fake Account Detection

Giao diện demo dùng **mô hình RF_B chính thức của TV2** (run `20261109_111834_1dc92972`, 50 cây, maxDepth 10).
Demo chỉ **đọc** mô hình và kết quả, không huấn luyện lại, không sửa file nào trong `models/`, `results/`, `data/`.

## Thư mục `demo/`

| File | Dùng để |
|---|---|
| `app.py` | Giao diện Streamlit (6 tab) |
| `tv2_nguon.py` | Đọc mô hình, results.csv, selection_*.json, train/test đã khoá; kiểm tra SHA-256 theo `HANDOVER_M5_MANIFEST.json` |
| `ve_hinh_tv2.py` | Vẽ 7 hình KQ_* tiếng Việt từ RF_A/RF_B (đã vẽ sẵn trong `figures_tv2/`) |
| `chay_demo.bat` | Mở demo (giao diện tối) |
| `figures_tv2/` | 7 hình kết quả |
| `figures_eda/` | 6 hình EDA của TV1 |

## Chạy

1. Thư mục `demo/` nằm ở **thư mục gốc repo** (ngang hàng `models/`, `results/`, `data/`, `.venv/`). `models/`, `results/`, `data/` không có trên GitHub: tải gói [Du_lieu_va_mo_hinh_Project19.zip](https://drive.google.com/file/d/1EjiImgGQO2EQub552rv4un-P94MLKvkG/view?usp=drive_link) và giải nén vào thư mục gốc repo.
2. Bật Java/Hadoop như khi chạy notebook (JAVA_HOME, HADOOP_HOME).
3. Ở thư mục gốc repo, chạy:

```powershell
.\demo\chay_demo.bat
```

Demo tự tìm mô hình ở `models/M4/20261109_111834_1dc92972/`. Nếu để chỗ khác thì đặt biến môi trường `TV2_DIR` trỏ tới thư mục chứa `models/`, `results/`, `data/`.

## Kiểm tra nhanh

- Tab **Phân tích hàng loạt → Tập test**: ma trận phải ra **210 / 7 / 9 / 1.814** (khớp `RF_B_confusion`).
- Tab **Kết quả mô hình → Kiểm tra SHA-256**: phải khớp toàn bộ file trong manifest.
