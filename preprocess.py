import pandas as pd

# Load from your specific path
path = r"D:\women\menstrual_cycle_dataset_with_factors.csv"
df = pd.read_csv(path)

# CRITICAL: Strip hidden spaces from headers
df.columns = df.columns.str.strip()