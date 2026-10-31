import glob
import os

import config
from src.spark_session import get_spark

spark = get_spark("KiemTraDuLieu")
files = sorted(p for p in glob.glob(str(config.RAW / "**" / "*.csv"), recursive=True)
               if os.path.isfile(p))
out = [f"Tìm thấy {len(files)} file CSV"]
for p in files:
    df = spark.read.csv(p, header=True, multiLine=True, escape='"')
    out += ["", f"=== {p}  ({os.path.getsize(p) / 1e6:.1f} MB)",
            f"Số dòng: {df.count()}", "Cột: " + ", ".join(df.columns)]
    print("Xong:", p)
with open("ket_qua_kiem_tra.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("Đã lưu ket_qua_kiem_tra.txt")