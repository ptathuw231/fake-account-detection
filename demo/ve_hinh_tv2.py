"""Vẽ 7 hình kết quả tiếng Việt từ mô hình CHÍNH THỨC của TV2 (không huấn luyện lại).

Chạy ở thư mục gốc repo:  .venv\\Scripts\\python.exe <thư mục demo>\\ve_hinh_tv2.py
Hình lưu vào <thư mục demo>/figures_tv2/.
"""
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
import seaborn as sns
from pyspark.ml import PipelineModel
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src.spark_session import get_spark
import tv2_nguon as T

thieu = T.thieu_file()
if thieu:
    sys.exit("Chưa thấy file của TV2:\n  " + "\n  ".join(thieu))

FIG = HERE / "figures_tv2"
FIG.mkdir(exist_ok=True)
spark = get_spark("Ve hinh TV2")
_, test = T.doc_tap(spark)
results = T.doc_ket_qua()

phay = mt.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
TEN_BO = {"A": "Bộ A (hồ sơ)", "B": "Bộ B (hồ sơ + hành vi)"}
TEN_MH = {"LR": "Logistic Regression", "DT": "Decision Tree", "RF": "Random Forest"}
TEN_DT = {"statuses_count": "Số tweet đã đăng", "followers_count": "Số người theo dõi",
          "friends_count": "Số người đang theo dõi", "favourites_count": "Số lượt thích",
          "listed_count": "Số danh sách được thêm vào", "follower_friend_ratio": "Tỉ lệ followers / friends",
          "has_description": "Có mô tả hồ sơ", "description_len": "Độ dài mô tả",
          "has_url": "Có link trong hồ sơ", "screen_name_len": "Độ dài tên tài khoản",
          "digits_in_name": "Số chữ số trong tên", "default_profile_image": "Ảnh đại diện mặc định",
          "avg_tweet_len": "Độ dài tweet trung bình", "std_tweet_len": "Độ lệch chuẩn độ dài tweet",
          "retweet_ratio": "Tỉ lệ retweet", "url_ratio": "Tỉ lệ tweet có link",
          "hashtag_ratio": "Tỉ lệ tweet có hashtag", "mention_ratio": "Tỉ lệ tweet nhắc tên người khác",
          "duplicate_ratio": "Tỉ lệ tweet trùng lặp", "std_tweet_len_missing": "Cờ: chỉ có 1 tweet"}

# 1) F1 và Recall lớp giả: bộ A so với bộ B (6 mô hình, số chính thức của TV2)
ve = results.assign(bo=results["feature_set"].map(TEN_BO))
for metric, ten in [("f1_fake", "F1 (lớp giả)"), ("recall_fake", "Recall (lớp giả)")]:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=ve, x="model", y=metric, hue="bo", order=["LR", "DT", "RF"], ax=ax,
                palette=["#4C72B0", "#DD8452"])
    for cot in ax.containers:
        ax.bar_label(cot, labels=[f"{v:.3f}".replace(".", ",") for v in cot.datavalues], fontsize=8, padding=2)
    ax.set_ylim(0, 1.08); ax.yaxis.set_major_formatter(phay)
    ax.set_xlabel("Mô hình"); ax.set_ylabel(ten); ax.set_title(ten + " trên tập test")
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / f"KQ_{metric}_A_vs_B.png", dpi=150); plt.close(fig)

# 2) Ma trận nhầm lẫn và ROC của mô hình tốt nhất mỗi bộ (chọn theo F1 giả CV, như TV2)
best = results.loc[results.groupby("feature_set")["cv_f1_fake"].idxmax()]
for _, r in best.iterrows():
    model = PipelineModel.load(str(T.MODELS / f"{r['model']}_{r['feature_set']}"))
    pdf = model.transform(test).select("label", "prediction", "probability").toPandas()
    ten_hinh = f"{TEN_BO[r['feature_set']]} – {TEN_MH[r['model']]}"

    cm = confusion_matrix(pdf["label"], pdf["prediction"])
    print(r["feature_set"], r["model"], "ma trận nhầm lẫn:", cm.ravel().tolist())
    chu = np.vectorize(lambda v: f"{v:,}".replace(",", "."))(cm)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    sns.heatmap(cm, annot=chu, fmt="", cmap="Blues", cbar=False, linewidths=2, linecolor="white",
                xticklabels=["Thật", "Giả"], yticklabels=["Thật", "Giả"], annot_kws={"size": 15}, ax=ax)
    ax.set_xlabel("Mô hình đoán"); ax.set_ylabel("Nhãn thật")
    ax.set_title("Ma trận nhầm lẫn\n" + ten_hinh)
    fig.tight_layout(); fig.savefig(FIG / f"KQ_confusion_{r['feature_set']}.png", dpi=150); plt.close(fig)

    score = pdf["probability"].apply(lambda v: float(v[1]))
    fpr, tpr, _ = roc_curve(pdf["label"], score)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(fpr, tpr, color="#4C72B0", lw=2, label=f"AUC = {auc(fpr, tpr):.3f}".replace(".", ","))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Đoán ngẫu nhiên")
    ax.xaxis.set_major_formatter(phay); ax.yaxis.set_major_formatter(phay)
    ax.set_xlabel("Tỉ lệ báo nhầm tài khoản thật (FPR)"); ax.set_ylabel("Tỉ lệ bắt đúng tài khoản giả (TPR)")
    ax.set_title("Đường ROC\n" + ten_hinh); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / f"KQ_roc_{r['feature_set']}.png", dpi=150); plt.close(fig)

# 3) Mức quan trọng đặc trưng – Random Forest bộ B (mô hình chính RF_B)
rf_b = PipelineModel.load(str(T.MODELS / "RF_B"))
cot = rf_b.stages[0].getInputCols()
imp = pd.Series(rf_b.stages[-1].featureImportances.toArray(), index=[TEN_DT[c] for c in cot]).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 6.5))
imp.plot.barh(ax=ax, color="#4C72B0")
ax.xaxis.set_major_formatter(phay); ax.set_xlabel("Mức quan trọng")
ax.set_title("Mức quan trọng đặc trưng – Random Forest, bộ B")
fig.tight_layout(); fig.savefig(FIG / "KQ_feature_importance.png", dpi=150); plt.close(fig)

spark.stop()
print("Xong: 7 hình trong", FIG)
