"""Lambda: runs when results/threshold_sweep.csv is written to S3.
Reads the sweep, writes results/summary.json (S3) and publishes the deployed-threshold
hit rate / error rate as CloudWatch metrics (namespace SemCache). Logs go to CloudWatch Logs."""
import csv, io, json, os, urllib.parse
import boto3

s3 = boto3.client("s3")
cw = boto3.client("cloudwatch")
DEPLOYED = float(os.environ.get("DEPLOYED_THRESHOLD", "0.85"))


def handler(event, context):
    for rec in event["Records"]:
        bucket = rec["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        print(json.dumps({"event": "sweep_uploaded", "bucket": bucket, "key": key}))
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode()
        rows = list(csv.DictReader(io.StringIO(body)))
        table = [{"threshold": float(r["threshold"]), "hit_rate": float(r["hit_rate"]),
                  "error_rate": float(r["error_rate"]), "cost_saved_pct": float(r["cost_saved_pct"]),
                  "avg_latency_s": float(r["avg_latency_s"])} for r in rows]
        deployed = min(table, key=lambda r: abs(r["threshold"] - DEPLOYED))
        lowest_err = min(table, key=lambda r: r["error_rate"])
        summary = {"source": key, "rows": len(table), "deployed": deployed,
                   "lowest_error_row": lowest_err,
                   "baseline_latency_s": float(rows[0]["baseline_latency_s"])}
        out_key = key.rsplit("/", 1)[0] + "/summary.json"
        s3.put_object(Bucket=bucket, Key=out_key, Body=json.dumps(summary, indent=2).encode(),
                      ContentType="application/json")
        cw.put_metric_data(Namespace="SemCache", MetricData=[
            {"MetricName": "SweepHitRateDeployed", "Value": deployed["hit_rate"] * 100, "Unit": "Percent"},
            {"MetricName": "SweepErrorRateDeployed", "Value": deployed["error_rate"] * 100, "Unit": "Percent"}])
        print(json.dumps({"event": "summary_written", "key": out_key, "deployed": deployed}))
    return {"status": "ok"}
