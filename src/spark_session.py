import os
import sys
from pyspark.sql import SparkSession

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


def get_spark(app="Project19", mem="4g"):
    return (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.driver.memory", mem)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.local.dir", "D:/spark_tmp")
        .getOrCreate()
    )