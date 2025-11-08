# synapsegrid_with_kaggle.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, sum as _sum, to_date
import pandas as pd
import time
import plotly.express as px

# ---------- Spark session ----------
spark = SparkSession.builder \
    .appName("SynapseGrid with block_0.csv") \
    .master("local[*]") \
    .getOrCreate()

csv_path = "/Users/thejuh/Downloads/archive-3/daily_dataset/daily_dataset/block_0.csv"

# ---------- Read CSV ----------
df = spark.read.csv(csv_path, header=True, inferSchema=True)
print("Total rows:", df.count())
print("Schema:")
df.printSchema()

# ---------- Basic cleaning ----------
# Parse 'day' into date if needed
try:
    df = df.withColumn("day_date", to_date(col("day")))
except Exception:
    # if parsing fails, keep original day column
    pass

# Fill missing energy_std with 0 (or you can choose mean)
df = df.na.fill({"energy_std": 0.0})

# ---------- Per-device aggregation ----------
# Compute average daily energy per device and total energy over dataset
device_stats = df.groupBy("LCLid").agg(
    avg("energy_sum").alias("avg_daily_energy"),
    _sum("energy_sum").alias("total_energy"),
    avg("energy_count").alias("avg_count")
)

print("Device stats (sample):")
device_stats.show(10, truncate=False)

# ---------- Optimization logic (SynapseGrid) ----------
# Convert to pandas for small-cardinality operations (we have ~50 devices)
device_pd = device_stats.toPandas()

# Compute cluster average energy (average of device avg_daily_energy)
cluster_avg = device_pd["avg_daily_energy"].mean()
print("Cluster average (avg_daily_energy):", cluster_avg)

# Mark overloaded devices and simulate an optimization (reduce by 10% or configurable)
REDUCTION_FACTOR = 0.10  # 10% saving simulation
device_pd["Optimized_total_energy"] = device_pd.apply(
    lambda r: r["total_energy"] * (1 - REDUCTION_FACTOR) if r["avg_daily_energy"] > cluster_avg else r["total_energy"],
    axis=1
)

# Totals and improvements
total_before = device_pd["total_energy"].sum()
total_after = device_pd["Optimized_total_energy"].sum()
improvement_pct = (total_before - total_after) / total_before * 100.0

print(f"Total energy before: {total_before:.3f}")
print(f"Total energy after (simulated): {total_after:.3f}")
print(f"Estimated improvement: {improvement_pct:.2f} %")

# ---------- Save report ----------
timestamp = time.strftime("%Y%m%d_%H%M%S")
out_csv = f"synapse{timestamp}.csv"
device_pd.to_csv(out_csv, index=False)
print("Report saved:", out_csv)

# ---------- Visualization ----------
fig = px.bar(
    device_pd.sort_values("total_energy", ascending=False).head(20),
    x="LCLid",
    y=["total_energy", "Optimized_total_energy"],
    title="Top 20 devices: Energy Before vs After (simulated optimization)",
    barmode="group",
    labels={"value":"Energy (kWh approx)"}
)
html_out = f"synapse{timestamp}.html"
fig.write_html(html_out)
print("Chart saved:", html_out)

spark.stop()
print("Done.")
