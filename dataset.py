import pandas as pd
df = pd.read_parquet('Syn-training.parquet')
print(df.columns.tolist())
print(df.head())

print(df.describe())

print(df['Label'].value_counts())