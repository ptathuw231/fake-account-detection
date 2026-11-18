"""Vẽ lại các hình kết quả trong báo cáo (Chương 5) từ kết quả CHÍNH THỨC của lần huấn luyện M4.

Không huấn luyện lại, không sửa file kết quả nào; chỉ đọc results.csv, selection_*.json, test_*.json
và các hình đã có trong demo/figures_tv2/.

Hình tạo ra (lưu vào demo/figures_bao_cao/):
    Hinh_5_1_cv_grid.png          F1 kiểm định chéo theo từng bộ tham số (selection_*.json)
    Hinh_5_2_test_metrics.png     5 độ đo của 6 mô hình trên tập Test (results.csv)
    Hinh_5_6_confusion_AB.png     Ma trận nhầm lẫn RF bộ A và bộ B (ghép từ figures_tv2)
    Hinh_5_7_roc_AB.png           Đường ROC RF bộ A và bộ B (ghép từ figures_tv2)
    Hinh_5_8_loi_theo_nhom.png    Số tài khoản bị đoán sai theo nhóm của RF bộ B (cần Spark)
    Hinh_5_10_thoi_gian.png       Thời gian chọn tham số và huấn luyện (results.csv)
    Hinh_5_11_so_sanh_cong_bo.png So sánh với các kết quả đã công bố

Các hình 5.4, 5.5, 5.9 do demo/ve_hinh_tv2.py vẽ; hình 4.2, 4.3 do notebook 01 vẽ.

Chạy ở thư mục gốc repo (sau khi giải nén gói dữ liệu):
    .venv\\Scripts\\python.exe demo\\ve_hinh_bao_cao.py
Thêm --khong-spark để bỏ qua Hình 5.8 (không cần khởi động Spark).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
from PIL import Image

import tv2_nguon as T

FIG = HERE / "figures_bao_cao"
FIG.mkdir(exist_ok=True)
FIG_TV2 = HERE / "figures_tv2"
XANH, CAM, DO = "#4C72B0", "#DD8452", "#C44E52"
MAU5 = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def so_vn(nd=3):
    """Định dạng số kiểu Việt Nam (dấu phẩy thập phân) với nd chữ số sau dấu phẩy."""
    return mt.FuncFormatter(lambda x, _: f"{x:.{nd}f}".replace(".", ","))


def nhan(v, nd=3):
    return f"{v:.{nd}f}".replace(".", ",")


def luu(fig, ten):
    fig.tight_layout()
    fig.savefig(FIG / ten, dpi=160)
    plt.close(fig)
    print("  đã lưu", ten)


if not (T.RES / "results.csv").exists():
    sys.exit(f"Chưa thấy {T.RES / 'results.csv'} – hãy giải nén gói dữ liệu vào thư mục gốc repo.")

kq = pd.read_csv(T.RES / "results.csv")
kq["ten"] = kq["model"] + "-" + kq["feature_set"]
thu_tu = ["LR-A", "DT-A", "RF-A", "LR-B", "DT-B", "RF-B"]
kq = kq.set_index("ten").loc[thu_tu].reset_index()

# Hình 5.1 – F1 kiểm định chéo theo từng bộ tham số
print("Hình 5.1")
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
for ax, mh in zip(axes, ["LR", "DT", "RF"]):
    for bo, mau, dau in [("A", XANH, "o"), ("B", CAM, "s")]:
        j = json.loads((T.RES / f"selection_{mh}_{bo}.json").read_text(encoding="utf-8"))
        luoi, diem = j["grid"], j["cv_scores"]
        if mh == "LR":
            x = [nhan(g["regParam"], 2).rstrip("0").rstrip(",") or "0" for g in luoi]
        elif mh == "DT":
            x = [str(g["maxDepth"]) for g in luoi]
        else:
            x = [f"{g['numTrees']} cây\nsâu {g['maxDepth']}" for g in luoi]
        ax.plot(x, diem, marker=dau, color=mau, label=f"Bộ {bo}")
    ax.set_title(mh)
    ax.set_xlabel({"LR": "regParam", "DT": "maxDepth", "RF": ""}[mh])
    ax.yaxis.set_major_formatter(so_vn(3 if mh == "LR" else 4))
    if mh == "DT":
        ax.yaxis.set_major_locator(mt.MultipleLocator(0.0005))
    ax.grid(alpha=0.3)
    ax.tick_params(axis="x", labelsize=8)
axes[0].set_ylabel("F1 lớp giả (CV 3-fold)")
axes[0].legend(fontsize=8)
luu(fig, "Hinh_5_1_cv_grid.png")

# Hình 5.2 – 5 độ đo của 6 mô hình trên tập Test
print("Hình 5.2")
do_do = [("accuracy", "Accuracy"), ("precision_fake", "Precision"), ("recall_fake", "Recall"),
         ("f1_fake", "F1"), ("auc", "AUC")]
fig, ax = plt.subplots(figsize=(8, 4))
rong = 0.16
for i, (cot, ten) in enumerate(do_do):
    ax.bar(np.arange(6) + (i - 2) * rong, kq[cot], rong, label=ten, color=MAU5[i])
ax.set_xticks(np.arange(6), thu_tu)
ax.set_ylim(0.94, 1.005)
ax.yaxis.set_major_formatter(so_vn(2))
ax.set_ylabel("Giá trị trên tập Test")
ax.set_title("So sánh 6 mô hình theo 5 độ đo (tập Test)")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=8)
ax.grid(axis="y", alpha=0.3)
luu(fig, "Hinh_5_2_test_metrics.png")

# Hình 5.6, 5.7 – ghép hình của bộ A (trái) và bộ B (phải) do ve_hinh_tv2.py vẽ
for so, loai in [("5_6", "confusion"), ("5_7", "roc")]:
    print(f"Hình {so.replace('_', '.')}")
    hai = [FIG_TV2 / f"KQ_{loai}_{bo}.png" for bo in "AB"]
    if not all(p.exists() for p in hai):
        print("  bỏ qua: chưa có", ", ".join(p.name for p in hai), "– chạy demo/ve_hinh_tv2.py trước")
        continue
    anh = [Image.open(p).convert("RGB") for p in hai]
    cao = max(a.height for a in anh)
    ghep = Image.new("RGB", (sum(a.width for a in anh) + 40, cao), "white")
    ghep.paste(anh[0], (0, 0))
    ghep.paste(anh[1], (anh[0].width + 40, 0))
    ten = {"confusion": "Hinh_5_6_confusion_AB.png", "roc": "Hinh_5_7_roc_AB.png"}[loai]
    ghep.save(FIG / ten)
    print("  đã lưu", ten)

# Hình 5.10 – thời gian chọn tham số và huấn luyện lại
print("Hình 5.10")
fig, ax = plt.subplots(figsize=(6.4, 3.8))
mh3 = ["LR", "DT", "RF"]
for k, (bo, mau, ten) in enumerate([("A", XANH, "Bộ A (hồ sơ)"), ("B", CAM, "Bộ B (hồ sơ + hành vi)")]):
    t = [float(kq[(kq["model"] == m) & (kq["feature_set"] == bo)]["train_time_s"].iloc[0]) for m in mh3]
    cot = ax.bar(np.arange(3) + (k - 0.5) * 0.38, t, 0.38, color=mau, label=ten)
    ax.bar_label(cot, labels=[nhan(v, 1) for v in t], padding=2, fontsize=9)
ax.set_xticks(np.arange(3), ["Logistic Regression", "Decision Tree", "Random Forest"])
ax.set_ylabel("Thời gian (giây)")
ax.set_ylim(0, kq["train_time_s"].max() * 1.15)
ax.set_title("Thời gian chọn tham số (CV 3-fold) và huấn luyện lại")
ax.legend(loc="upper left")
luu(fig, "Hinh_5_10_thoi_gian.png")

# Hình 5.11 – so sánh với các kết quả đã công bố (số liệu lấy từ bài báo, xem Bảng 5.4 của báo cáo)
print("Hình 5.11")
rf_b = kq[kq["ten"] == "RF-B"].iloc[0]
cong_bo = [  # (tên, Accuracy, AUC); None = bài báo không công bố
    ("Cresci và cs.\n2015 (RF)", 0.987, 0.995),
    ("Kudugunta,\nFerrara 2018 (RF)", 0.984, 0.985),
    ("Kudugunta,\nFerrara 2018\n(AdaBoost+SMOTE)", 0.998, 0.998),
    ("Yang và cs.\n2020 (RF) [Feng 2021]", 0.985, None),
    ("Nhóm\n(RF, bộ B)", float(rf_b["accuracy"]), float(rf_b["auc"])),
]
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(cong_bo))
for k, (chi_so, mau, ten) in enumerate([(1, XANH, "Accuracy"), (2, CAM, "AUC")]):
    for i, dong in enumerate(cong_bo):
        v = dong[chi_so]
        if v is None:
            ax.text(i + (k - 0.5) * 0.36, 0.952, "không\ncông bố", ha="center", fontsize=7, color="grey")
            continue
        ax.bar(i + (k - 0.5) * 0.36, v, 0.36, color=mau, label=ten if i == 0 else None)
        ax.text(i + (k - 0.5) * 0.36, v + 0.0008, nhan(v), ha="center", fontsize=7)
ax.set_xticks(x, [d[0] for d in cong_bo], fontsize=7)
ax.set_ylim(0.95, 1.005)
ax.yaxis.set_major_formatter(so_vn(2))
ax.set_title("So sánh với các phương pháp đã công bố trên dữ liệu Cresci")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
ax.grid(axis="y", alpha=0.3)
luu(fig, "Hinh_5_11_so_sanh_cong_bo.png")

# Hình 5.8 – số tài khoản bị đoán sai theo nhóm của mô hình chính (RF bộ B) – cần Spark
if "--khong-spark" in sys.argv:
    print("Bỏ qua Hình 5.8 (--khong-spark)")
else:
    print("Hình 5.8 (khởi động Spark)")
    thieu = T.thieu_file()
    if thieu:
        sys.exit("Chưa thấy file:\n  " + "\n  ".join(thieu))
    from pyspark.ml import PipelineModel
    from src.spark_session import get_spark

    spark = get_spark("Ve hinh bao cao")
    _, test = T.doc_tap(spark)
    model = PipelineModel.load(str(T.MODELS / "RF_B"))
    pdf = model.transform(test).select("group", "label", "prediction").toPandas()
    spark.stop()
    pdf["sai"] = (pdf["label"] != pdf["prediction"]).astype(int)
    nhom = pdf.groupby("group").agg(sai=("sai", "sum"), tong=("sai", "size"))
    thu_tu_nhom = ["genuine_accounts", "fake_followers", "social_spambots_1", "social_spambots_2",
                   "social_spambots_3", "traditional_spambots_1"]
    nhom = nhom.reindex([g for g in thu_tu_nhom if g in nhom.index])
    print(nhom.to_string())
    print("  tổng sai:", int(nhom["sai"].sum()), "/", int(nhom["tong"].sum()))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    mau = [DO if g == "genuine_accounts" else XANH for g in nhom.index]
    ax.barh(nhom.index[::-1], nhom["sai"][::-1], color=mau[::-1])
    for i, (g, r) in enumerate(nhom[::-1].iterrows()):
        ax.text(r["sai"] + 0.1, i, f"{int(r['sai'])}/{int(r['tong'])}", va="center", fontsize=9)
    ax.set_xlim(0, nhom["sai"].max() + 2)
    ax.set_xlabel("Số tài khoản bị dự đoán sai")
    ax.set_title("Lỗi của Random Forest bộ B theo nhóm (tập Test)")
    luu(fig, "Hinh_5_8_loi_theo_nhom.png")

print("Xong: hình lưu trong", FIG)
