import os, time, json, threading
import numpy as np, faiss, boto3
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL_ID = os.environ.get("MODEL_ID", "eu.amazon.nova-lite-v1:0")
THRESHOLD = float(os.environ.get("THRESHOLD", 0.85))
PRICE_IN, PRICE_OUT = 0.065 / 1e6, 0.26 / 1e6

app = FastAPI(title="Semantic Cache")
enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
br = boto3.client("bedrock-runtime", region_name="eu-north-1")
index = faiss.IndexFlatIP(384)
answers, lock = [], threading.Lock()
stats = dict(requests=0, hits=0, misses=0, cost_spent=0.0, cost_saved=0.0)

class Q(BaseModel):
    prompt: str

@app.get("/health")
def health():
    return {"status": "ok", "cache_size": len(answers)}

@app.get("/stats")
def get_stats():
    r = stats["requests"]
    return {**stats, "hit_rate": stats["hits"] / r if r else 0, "threshold": THRESHOLD}

@app.post("/query")
def query(q: Q):
    t0 = time.perf_counter()
    v = enc.encode([q.prompt], normalize_embeddings=True).astype("float32")
    with lock:
        sim, i = (index.search(v, 1) if index.ntotal else (np.array([[0.0]]), np.array([[-1]])))
    sim, i = float(sim[0][0]), int(i[0][0])
    stats["requests"] += 1
    if i >= 0 and sim >= THRESHOLD:
        stats["hits"] += 1
        a = answers[i]
        stats["cost_saved"] += a["cost"]
        out = dict(hit=True, similarity=round(sim, 4), answer=a["text"], matched=a["prompt"])
    else:
        r = br.converse(modelId=MODEL_ID, messages=[{"role": "user", "content": [{"text": q.prompt}]}],
                        inferenceConfig={"maxTokens": 200, "temperature": 0})
        text = r["output"]["message"]["content"][0]["text"]
        u = r["usage"]; cost = u["inputTokens"] * PRICE_IN + u["outputTokens"] * PRICE_OUT
        with lock:
            index.add(v); answers.append(dict(prompt=q.prompt, text=text, cost=cost))
        stats["misses"] += 1; stats["cost_spent"] += cost
        out = dict(hit=False, similarity=round(sim, 4), answer=text)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    print(json.dumps(dict(ts=time.time(), hit=out["hit"], sim=out["similarity"], latency_ms=out["latency_ms"])), flush=True)
    return out

cw = boto3.client("cloudwatch", region_name="eu-north-1")
_last = dict(requests=0, hits=0, misses=0, cost_saved=0.0, cost_spent=0.0)

def publish_metrics():
    while True:
        time.sleep(60)
        try:
            cur = dict(stats)
            d = {k: cur[k] - _last[k] for k in _last}
            _last.update({k: cur[k] for k in _last})
            data = [
                dict(MetricName="Requests", Value=d["requests"], Unit="Count"),
                dict(MetricName="CacheHits", Value=d["hits"], Unit="Count"),
                dict(MetricName="CacheMisses", Value=d["misses"], Unit="Count"),
                dict(MetricName="CostSavedUSD", Value=d["cost_saved"]),
                dict(MetricName="CostSpentUSD", Value=d["cost_spent"]),
                dict(MetricName="CacheSize", Value=len(answers), Unit="Count"),
            ]
            if d["requests"] > 0:
                data.append(dict(MetricName="HitRate",
                                 Value=100.0 * d["hits"] / d["requests"], Unit="Percent"))
            cw.put_metric_data(Namespace="SemCache", MetricData=data)
        except Exception as e:
            print(json.dumps(dict(ts=time.time(), metric_error=str(e))), flush=True)

threading.Thread(target=publish_metrics, daemon=True).start()
