import os, pandas as pd, boto3, io
from datasets import load_dataset
BUCKET = os.environ["BUCKET"]  # export BUCKET=<your-bucket> before running
s3 = boto3.client("s3", region_name="eu-north-1")

ds = load_dataset("nyu-mll/glue", "qqp")
raw = pd.concat([ds["train"].to_pandas(), ds["validation"].to_pandas()])
print("raw rows:", len(raw))
s3.put_object(Bucket=BUCKET, Key="raw/qqp_raw.csv", Body=raw.to_csv(index=False).encode())

df = raw.rename(columns={"label": "is_duplicate"})
df = df[["question1", "question2", "is_duplicate"]].dropna().drop_duplicates()
df["question1"] = df["question1"].str.strip()
df["question2"] = df["question2"].str.strip()
df = df[(df.question1.str.len() > 5) & (df.question2.str.len() > 5)]
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print("clean rows:", len(df), "| duplicate rate:", round(df.is_duplicate.mean(), 3))
s3.put_object(Bucket=BUCKET, Key="processed/qqp_clean.csv", Body=df.to_csv(index=False).encode())
print("uploaded to s3://%s/raw/ and processed/" % BUCKET)
