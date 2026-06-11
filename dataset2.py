import pyarrow.parquet as pq

# 1. Point to the file (This does NOT load the data into RAM)
parquet_file = pq.ParquetFile('Syn-training.parquet')

# 2. Extract and print only the embedded schema/metadata footer
print(parquet_file.schema)