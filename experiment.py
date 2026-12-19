import os, io, time, json, platform
import numpy as np, pandas as pd, boto3, faiss, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sentence_transformers, torch
from sentence_transformers import SentenceTransformer

BUCKET = os.environ["BUCKET"]  # export BUCKET=<your-bucket> before running
MODEL_ID = os.environ.get("MODEL_ID", "eu.amazon.nova-lite-v1:0")
N = int(os.environ.get("N", 5000))          # number of QQP pairs used
N_LLM = int(os.environ.get("N_LLM", 100))   # real Bedrock calls
SEED = 42
PRICE_IN, PRICE_OUT = 0.065 / 1e6, 0.26 / 1e6   # Nova Lite, USD per token
np.random.seed(SEED)

s3 = boto3.client("s3", region_name="eu-north-1")
br = boto3.client("bedrock-runtime", region_name="eu-north-1")
df = pd.read_csv(io.BytesIO(s3.get_object(Bucket=BUCKET, Key="processed/qqp_clean.csv")["Body"].read()))
df = df.sample(n=N, random_state=SEED).reset_index(drop=True)
print("pairs used:", len(df), "| duplicate rate:", round(df.is_duplicate.mean(), 3))

# ---- embeddings ----
enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
E1 = enc.encode(df.question1.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype("float32")
E2 = enc.encode(df.question2.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype("float32")
index = faiss.IndexFlatIP(E1.shape[1]); index.add(E1)       # cache = all question1
sims, idx = index.search(E2, 1); sims, idx = sims[:, 0], idx[:, 0]

# ---- cache lookup latency (embed + search, single query) ----
lat = []
for q in df.question2[:200]:
    t = time.perf_counter()
    v = enc.encode([q], normalize_embeddings=True).astype("float32"); index.search(v, 1)
    lat.append(time.perf_counter() - t)
hit_lat = float(np.mean(lat))

# ---- real LLM calls (baseline cost + latency) ----
llm_lat, llm_cost, tok_in, tok_out = [], [], [], []
for q in df.question2[:N_LLM]:
    for attempt in range(4):
        try:
            t = time.perf_counter()
            r = br.converse(modelId=MODEL_ID, messages=[{"role": "user", "content": [{"text": q}]}],
                            inferenceConfig={"maxTokens": 200, "temperature": 0})
            llm_lat.append(time.perf_counter() - t)
            u = r["usage"]; tok_in.append(u["inputTokens"]); tok_out.append(u["outputTokens"])
            llm_cost.append(u["inputTokens"] * PRICE_IN + u["outputTokens"] * PRICE_OUT)
            break
        except Exception as e:
            print("retry", attempt, str(e)[:80]); time.sleep(2 ** attempt)
avg_llm_lat, avg_llm_cost = float(np.mean(llm_lat)), float(np.mean(llm_cost))
print(f"LLM calls: {len(llm_lat)} | avg latency {avg_llm_lat:.3f}s | avg cost ${avg_llm_cost:.6f} | cache lookup {hit_lat*1000:.1f} ms")

# ---- threshold sweep ----
labels = df.is_duplicate.values
own = idx == np.arange(N)          # matched its own pair partner
rows = []
for t in np.round(np.arange(0.60, 0.96, 0.05), 2):
    hit = sims >= t
    correct = hit & own & (labels == 1)       # right answer reused
    wrong = hit & ~correct                    # conservative: anything else counts as wrong
    h, w = int(hit.sum()), int(wrong.sum())
    rows.append(dict(threshold=t, hit_rate=h / N, correct_hit_rate=int(correct.sum()) / N,
                     error_rate=(w / h) if h else 0.0, wrong_answers=w,
                     cost_baseline=N * avg_llm_cost, cost_cache=(N - h) * avg_llm_cost,
                     cost_saved=h * avg_llm_cost, cost_saved_pct=100 * h / N,
                     avg_latency_s=(h * hit_lat + (N - h) * avg_llm_lat) / N,
                     baseline_latency_s=avg_llm_lat))
res = pd.DataFrame(rows)

# exact-match baseline
s1 = set(df.question1.str.lower().str.strip())
exact_hits = int(df.question2.str.lower().str.strip().isin(s1).sum())
print("exact-match cache hit rate:", exact_hits / N)
pd.set_option("display.width", 200); print(res.round(4).to_string(index=False))

# ---- save + plot ----
os.makedirs("results", exist_ok=True)
res.to_csv("results/threshold_sweep.csv", index=False)
json.dump(dict(seed=SEED, N=N, N_LLM=len(llm_lat), model_id=MODEL_ID, avg_llm_latency_s=avg_llm_lat,
               avg_llm_cost_usd=avg_llm_cost, avg_tokens_in=float(np.mean(tok_in)), avg_tokens_out=float(np.mean(tok_out)),
               cache_lookup_s=hit_lat, exact_match_hit_rate=exact_hits / N, python=platform.python_version(),
               torch=torch.__version__, sentence_transformers=sentence_transformers.__version__,
               faiss=faiss.__version__, embed_model="all-MiniLM-L6-v2"),
          open("results/run_config.json", "w"), indent=2)
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
ax[0,0].plot(res.threshold, res.hit_rate*100, "o-"); ax[0,0].set_title("Hit rate (%)")
ax[0,1].plot(res.threshold, res.error_rate*100, "o-", c="red"); ax[0,1].set_title("Error rate among hits (%)")
ax[1,0].plot(res.threshold, res.cost_saved_pct, "o-", c="green"); ax[1,0].set_title("Cost saved vs baseline (%)")
ax[1,1].plot(res.threshold, res.avg_latency_s, "o-", label="semantic cache")
ax[1,1].axhline(avg_llm_lat, ls="--", c="gray", label="baseline (no cache)"); ax[1,1].legend(); ax[1,1].set_title("Avg latency (s)")
for a in ax.flat: a.set_xlabel("similarity threshold"); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/threshold_sweep.png", dpi=150)
for f in ["threshold_sweep.csv", "threshold_sweep.png", "run_config.json"]:
    s3.upload_file(f"results/{f}", BUCKET, f"results/{f}")
print("saved to s3://%s/results/" % BUCKET)
