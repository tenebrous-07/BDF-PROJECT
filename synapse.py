# synapsegrid.py
# -----------------------------------------------
# SynapseGrid: Energy-Aware Big Data Framework
# -----------------------------------------------
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, sum as _sum
import random, time
import pandas as pd
import plotly.express as px

# -----------------------------------------------
# 1. Spark Session
# -----------------------------------------------
spark = SparkSession.builder \
    .appName("SynapseGrid Energy Framework") \
    .getOrCreate()

# -----------------------------------------------
# 2. Simulated Cluster Tasks
# -----------------------------------------------
def generate_task_data(n_tasks=100):
    records = []
    for i in range(n_tasks):
        data_size = random.randint(50, 500)          # in MB
        exec_time = random.uniform(0.5, 5.0)         # in seconds
        node = random.choice(["Node-A", "Node-B", "Node-C"])
        energy = round((data_size * 0.02) + (exec_time * 0.3) + random.uniform(0, 1), 2)
        records.append((i, node, data_size, exec_time, energy))
    return records

data = generate_task_data(120)

columns = ["TaskID", "Node", "DataSizeMB", "ExecTimeSec", "EnergyUsedWh"]
df = spark.createDataFrame(data, columns)

# -----------------------------------------------
# 3. Compute Node-Level Metrics
# -----------------------------------------------
node_stats = df.groupBy("Node").agg(
    avg("DataSizeMB").alias("AvgData"),
    avg("ExecTimeSec").alias("AvgTime"),
    _sum("EnergyUsedWh").alias("TotalEnergy")
)

# -----------------------------------------------
# 4. Optimize Load (Energy Rebalancing Simulation)
# -----------------------------------------------
def rebalance_energy(pdf):
    # Reduce energy if a node is overloaded (> average energy)
    avg_energy = pdf["TotalEnergy"].mean()
    pdf["OptimizedEnergy"] = pdf.apply(
        lambda r: r["TotalEnergy"] * 0.9 if r["TotalEnergy"] > avg_energy else r["TotalEnergy"],
        axis=1)
    return pdf

node_pd = node_stats.toPandas()
node_pd = rebalance_energy(node_pd)
total_before = node_pd["TotalEnergy"].sum()
total_after = node_pd["OptimizedEnergy"].sum()

print("\n--- ENERGY REPORT ---")
print(node_pd)
print(f"\nTotal Energy Before: {round(total_before,2py)} Wh")
print(f"Total Energy After Optimization: {round(total_after,2)} Wh")
print(f"Efficiency Gain: {round((total_before-total_after)/total_before*100,2)} %")

# -----------------------------------------------
# 5. Visualization
# -----------------------------------------------
fig = px.bar(node_pd, x="Node", y=["TotalEnergy", "OptimizedEnergy"],
             title="Energy Consumption Before vs After Optimization",
             barmode="group",
             labels={"value":"Energy (Wh)","Node":"Cluster Node"})
fig.show()

# Optional: Save report
timestamp = time.strftime("%Y%m%d_%H%M%S")
node_pd.to_csv(f"synapsegrid_report_{timestamp}.csv", index=False)
spark.stop()
