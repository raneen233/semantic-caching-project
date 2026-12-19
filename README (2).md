# Semantic Caching for Cost- and Latency-Efficient LLM Applications (AWS)

CS489 Cloud Computing - Phase 2. Team: Farah Ashraf (246165), Raneen Abdelfatah (246737), Shahd Mustafa (245931).

A FastAPI service that answers prompts from a cache when a new prompt is semantically similar to a
stored one (all-MiniLM-L6-v2 embeddings + FAISS cosine similarity) and calls Amazon Bedrock only on a
miss. We study the similarity threshold's trade-off between hit rate, cost saved and wrong answers
on Quora Question Pairs (QQP).

## Architecture (eu-north-1)
Client -> Application Load Balancer (`semcache-alb`, HTTP listener on port 80, forwarding to targets on port 8000) -> Auto Scaling group (`semcache-asg`,
2-4 x c7i-flex.large, eu-north-1a / eu-north-1b, private subnets) -> Amazon Bedrock.
- VPC with 2 public and 2 private subnets, Internet Gateway, NAT gateway, S3 gateway endpoint
- S3 bucket with `raw/`, `processed/`, `results/`, `code/`; Block Public Access on, versioning on
- EC2 instance profile (IAM role) for S3, Bedrock and CloudWatch; no access keys in code
- Session Manager for access (no SSH rule)
- CloudWatch: dashboard `semcache-dashboard`, alarm `semcache-cpu-high` -> SNS email
- Auto Scaling: target tracking on average CPU (see report for the target used in the test)

## Files
| File | Purpose |
|---|---|
| `app.py` | FastAPI service: `/query`, `/health`, `/stats` |
| `prep_data.py` | Cleans QQP (drop nulls, dedupe) and writes `processed/` to S3 |
| `experiment.py` | Baseline vs semantic cache, threshold sweep, writes `results/` to S3 |
| `load.py`, `load2.py` | Load generators used for the scaling test |
| `semcache.service` | systemd unit |
| `setup.sh` | Instance setup script (no user data in the launch template) |

## Setup
1. Create the S3 bucket and upload QQP to `raw/`. Create an EC2 role with S3 and Bedrock access
   (`bedrock:InvokeModel`) and attach it as an instance profile.
2. Launch an Amazon Linux 2023 instance (c7i-flex.large, 20 GiB EBS) in a private subnet.
3. Copy the repo files, then run: `BUCKET=<your-bucket> bash setup.sh`

## Reproduce each result
- Data preparation: `python prep_data.py`
- Threshold sweep (hit rate, wrong-hit rate, cost saved, latency): `python experiment.py`
  Results are written to `s3://<bucket>/results/`.
- Live demo: `curl -X POST http://<alb-dns>/query -H "Content-Type: application/json" -d '{"prompt":"what is a cache"}'`,
  then a paraphrase; `curl http://<alb-dns>/stats` shows hits and misses.
- Scaling test: edit the `URL` in `load2.py` to the ALB DNS name and run `python load2.py` (about 20 minutes).

## Results
- Load test: 83,045 successful requests, 74 errors (0.09%). The group scaled 2 -> 4 -> 2 instances;
  peak average CPU was 86.69%.
- Threshold sweep (5,000 QQP pairs, 100 real Amazon Nova Lite calls, seed 42; files in `results/`):

| Threshold | Hit rate | Error rate among hits | Cost saved | Avg latency |
|---|---|---|---|---|
| 0.70 | 62.2% | 54.8% | 62.2% | 0.45 s |
| 0.80 | 45.4% | 46.7% | 45.4% | 0.65 s |
| 0.85 (deployed) | 34.7% | 42.5% | 34.7% | 0.77 s |
| 0.90 | 23.7% | 36.1% | 23.7% | 0.90 s |
| 0.95 | 11.4% | 30.1% | 11.4% | 1.04 s |

  Baseline (no cache): 1.18 s per call. A cache lookup takes about 13 ms. Raising the threshold lowers the
  error rate but also the savings. The error metric is conservative: a hit counts as correct only if it
  matched its own QQP pair and that pair is labelled duplicate, so hits on non-duplicate pairs always
  count as wrong. See the report for the interpretation.

## Limitations
Each instance keeps its own in-memory cache, so a paraphrase can miss if the load balancer sends it
to a different instance. A shared cache (for example ElastiCache) is future work.
