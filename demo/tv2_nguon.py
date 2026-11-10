"""Đường dẫn và hàm đọc kết quả CHÍNH THỨC của TV2 (chỉ đọc, không sửa file nào của TV2).

Tự tìm thư mục TV2: biến môi trường TV2_DIR, hoặc repo chứa thư mục demo (máy TV2), hoặc bản giải nén M5_handover.zip (máy TV1).
"""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

RUN = "20261109_111834_1dc92972"                 # phiên huấn luyện chính thức M4 của TV2


def _tim_tv2():
    """Tìm thư mục có kết quả M4 của TV2: biến TV2_DIR → repo chứa thư mục demo → bản giải nén trên máy TV1."""
    ung_vien = [os.environ.get("TV2_DIR"), Path(__file__).resolve().parent.parent,
                r"D:\Project19\m5_giainen\fake-account-detection"]
    for p in ung_vien:
        if p and (Path(p) / "models" / "M4" / RUN / "RF_B").exists():
            return Path(p)
    return Path(ung_vien[1])


TV2 = _tim_tv2()
MODELS = TV2 / "models" / "M4" / RUN             # 6 PipelineModel: LR_A ... RF_B
RES = TV2 / "results" / "M4" / RUN               # results.csv, selection_*.json
DATA = TV2 / "data" / "M4"                       # features_B_final.parquet (đủ 20 đặc trưng)
PROC = TV2 / "data" / "processed"                # train_ids.csv, test_ids.csv đã khoá

A_COLS = ["statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count",
          "follower_friend_ratio", "has_description", "description_len", "has_url",
          "screen_name_len", "digits_in_name", "default_profile_image"]
HANH_VI = ["avg_tweet_len", "std_tweet_len", "retweet_ratio", "url_ratio",
           "hashtag_ratio", "mention_ratio", "duplicate_ratio", "std_tweet_len_missing"]
B_COLS = A_COLS + HANH_VI


def thieu_file():
    """Danh sách file/thư mục TV2 cần có mà chưa thấy (rỗng = đủ)."""
    can = [MODELS / "RF_B", MODELS / "RF_A", RES / "results.csv", DATA / "features_B_final.parquet",
           PROC / "train_ids.csv", PROC / "test_ids.csv"]
    return [str(p) for p in can if not p.exists()]


def _so(v):
    return f"{v:g}".replace(".", ",") if isinstance(v, float) else str(v)


def doc_ket_qua():
    """results.csv chính thức + điểm CV và tham số tốt nhất lấy từ selection_<mô hình>_<bộ>.json."""
    r = pd.read_csv(RES / "results.csv")
    cv, tham = [], []
    for _, x in r.iterrows():
        f = RES / f"selection_{x['model']}_{x['feature_set']}.json"
        if f.exists():
            j = json.loads(f.read_text(encoding="utf-8"))
            cv.append(float(j["cv_f1_fake"]))
            tham.append(", ".join(f"{k} = {_so(v)}" for k, v in j["grid"][j["best_index"]].items()))
        else:
            cv.append(float("nan"))
            tham.append("")
    return r.assign(cv_f1_fake=cv, tham_so=tham)


def doc_tap(spark):
    """Bảng 20 đặc trưng (kiểu double) + id, label, group; trả về (train, test) dạng Spark DataFrame."""
    from pyspark.sql import functions as F
    df = spark.read.parquet(str(DATA / "features_B_final.parquet"))
    df = df.drop("group") if "group" in df.columns else df
    df = df.select(F.col("id").cast("string").alias("id"), F.col("label").cast("int").alias("label"),
                   *[F.col(c).cast("double").alias(c) for c in B_COLS])
    tap = []
    for ten in ("train_ids.csv", "test_ids.csv"):
        ids = pd.read_csv(PROC / ten, dtype=str)[["id", "group"]]
        tap.append(df.join(spark.createDataFrame(ids), "id"))
    return tap[0], tap[1]


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for khoi in iter(lambda: f.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def xac_minh_sha():
    """Đối chiếu SHA-256 các file mô hình/kết quả/dữ liệu với HANDOVER_M5_MANIFEST.json của TV2 → (số khớp, tổng, danh sách lệch)."""
    man = TV2 / "HANDOVER_M5_MANIFEST.json"
    if not man.exists():
        return 0, 0, ["không thấy HANDOVER_M5_MANIFEST.json"]
    files = json.loads(man.read_text(encoding="utf-8")).get("files", {})
    # chỉ đối chiếu mô hình, kết quả và dữ liệu (code có thể đã được cập nhật sau khi bàn giao)
    files = {r: i for r, i in files.items()
             if r.removeprefix("fake-account-detection/").split("/")[0] in ("models", "results", "data")}
    khop, lech = 0, []
    for rel, info in files.items():
        p = TV2 / rel.removeprefix("fake-account-detection/")
        if p.is_file() and _sha(p) == info.get("sha256"):
            khop += 1
        else:
            lech.append(rel)
    return khop, len(files), lech
