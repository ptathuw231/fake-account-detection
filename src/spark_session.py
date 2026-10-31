import os
import sys
from pathlib import Path
from pyspark.sql import SparkSession

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# File tạm của Spark để trong thư mục repo -> máy nào cũng chạy được
SPARK_TMP = Path(__file__).resolve().parent.parent / "spark_tmp"
SPARK_TMP.mkdir(exist_ok=True)


def get_spark(app="Project19", mem="4g"):
    return (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.driver.memory", mem)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.local.dir", str(SPARK_TMP))
        .getOrCreate()
    )