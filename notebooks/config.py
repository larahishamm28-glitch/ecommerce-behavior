import os
import tempfile
from pathlib import Path

# ---- Project paths (portable) ----
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_CSV = str(PROJECT_ROOT / "data" / "raw" / "2019-Oct.csv")
SAMPLE_PARQUET = str(PROJECT_ROOT / "data" / "parquet" / "events_sample.parquet")
CLEAN_PARQUET = str(PROJECT_ROOT / "data" / "parquet" / "events_clean_fixed.parquet")
RESULTS_DIR = str(PROJECT_ROOT / "data" / "results")

# ---- Java and Hadoop settings ----
# Set these as environment variables on each machine if needed.
JAVA_HOME = os.environ.get("JAVA_HOME")
HADOOP_HOME = os.environ.get("HADOOP_HOME")

DRIVER_MEMORY = "4g"
SPARK_TEMP_DIR = str(Path(tempfile.gettempdir()) / "spark_temp")

# ---- Reproducibility ----
SEED = 42
SAMPLE_MOD = 5


def get_spark(app_name: str):
    if JAVA_HOME:
        os.environ["JAVA_HOME"] = JAVA_HOME
        java_bin = str(Path(JAVA_HOME) / "bin")
        os.environ["PATH"] = java_bin + os.pathsep + os.environ["PATH"]

    if HADOOP_HOME:
        os.environ["HADOOP_HOME"] = HADOOP_HOME
        os.environ["hadoop.home.dir"] = HADOOP_HOME
        hadoop_bin = str(Path(HADOOP_HOME) / "bin")
        os.environ["PATH"] = hadoop_bin + os.pathsep + os.environ["PATH"]

    from pyspark.sql import SparkSession

    Path(SPARK_TEMP_DIR).mkdir(parents=True, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    builder = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.driver.memory", DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", "50")
        .config("spark.local.dir", SPARK_TEMP_DIR)
    )

    if HADOOP_HOME:
        builder = builder.config(
            "spark.driver.extraJavaOptions",
            f"-Dhadoop.home.dir={HADOOP_HOME.replace(chr(92), '/')}"
        )

    spark = builder.getOrCreate()
    return spark