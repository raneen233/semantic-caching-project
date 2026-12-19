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
- EC2 instance profile (IAM role) for S3, Bedrock and CloudWatch; no access keys in code or in the repository
- IAM users: one per team member (`farah1`, `raneen`, `shahd2`) with `PowerUserAccess` + `IAMReadOnlyAccess` (no IAM management, no access keys); the application itself runs only with the least-privilege instance role
- Session Manager for access (no SSH rule)
- CloudWatch: dashboard `semcache-dashboard`, alarm `semcache-cpu-high` -> SNS email
- Auto Scaling: target tracking on average CPU, target 50% (scaling under load is shown in Results)

## Files
| File | Purpose |
|---|---|
| `app.py` | FastAPI service: `/query`, `/health`, `/stats` |
| `prep_data.py` | Cleans QQP (drop nulls, dedupe) and writes `processed/` to S3 |
| `experiment.py` | Baseline vs semantic cache, threshold sweep, writes `results/` to S3 |
| `load.py`, `load2.py` | Load generators used for the scaling test |
| `semcache.service` | systemd unit |
| `setup.sh` | Instance setup script (no user data in the launch template) |
| `requirements.txt` | Python dependencies (versions of the reported run pinned) |
| `cloudwatch-agent.json` | CloudWatch agent config: ships `/var/log/semcache/app.log` to log group `/semcache/app` |
| `iam/semcache-access.json` | Least-privilege inline policy for the EC2 role (S3 bucket + Nova Lite only) |
| `results/` | `threshold_sweep.csv/png`, `run_config.json` and `run.log` of the reported run (made on an EC2 instance) |

## Setup
Prerequisites: an AWS account, Bedrock model access enabled for Amazon Nova Lite in eu-north-1, and the
`eu.amazon.nova-lite-v1:0` inference profile available.

1. Create an S3 bucket (Block Public Access on, versioning on) with prefixes `raw/`, `processed/`, `results/`, `code/`.
2. Create IAM role `semcache-ec2-role` (trusted entity: EC2). Attach the AWS managed policies
   `AmazonSSMManagedInstanceCore` and `CloudWatchAgentServerPolicy`, and an inline policy from
   `iam/semcache-access.json` (replace `<YOUR-BUCKET>` and `<ACCOUNT-ID>`). EC2 uses it as an instance profile.
3. Launch an Amazon Linux 2023 instance (c7i-flex.large, 20 GiB EBS) in a private subnet with that instance profile.
   Connect with Session Manager (no key pair, no SSH).
4. Copy the repo files to the instance, then run: `bash setup.sh`
5. Export the bucket for the experiment scripts: `export BUCKET=<your-bucket>`

## AWS configuration (console, eu-north-1)
| Resource | Setting |
|---|---|
| VPC `semcache` | 2 public + 2 private subnets in eu-north-1a/1b; internet gateway; NAT gateway in a public subnet; S3 gateway endpoint on the private route tables |
| Route tables | public: `0.0.0.0/0` -> internet gateway; private: `0.0.0.0/0` -> NAT gateway, S3 prefix list -> gateway endpoint |
| ALB security group | inbound TCP 80 from `0.0.0.0/0` |
| App security group | inbound TCP 8000 from the ALB security group only; no SSH rule |
| AMI `semcache-ami-v2` | image of the instance from step 4 (service + CloudWatch agent installed) |
| Launch template `semcache-lt` | AMI above, c7i-flex.large, instance profile `semcache-ec2-role`, app security group |
| Target group `semcache-tg` | HTTP 8000, health check `/health`, stickiness on (load-balancer cookie, 1 h) so a client keeps hitting the same per-instance cache |
| ALB `semcache-alb` | internet-facing in both public subnets, listener HTTP 80 -> `semcache-tg` |
| Auto Scaling group `semcache-asg` | launch template `semcache-lt`, private subnets (1a, 1b), min 2 / max 4, attached to `semcache-tg`, ELB health checks, 300 s warmup |
| Scaling policy | target tracking on average CPU (50% target) |
| CloudWatch | dashboard `semcache-dashboard` (CPU, RequestCount, TargetResponseTime, GroupInServiceInstances, `SemCache` HitRate and CostSavedUSD); log group `/semcache/app`; alarm `semcache-cpu-high` (CPU > 70%) -> SNS email |
| IAM users | one IAM user per team member, `PowerUserAccess` + `IAMReadOnlyAccess`, no access keys |

Screenshots of each resource are in `screenshots/`.

## Reproduce each result
- Data preparation: `export BUCKET=<your-bucket>; python prep_data.py`
- Threshold sweep (hit rate, wrong-hit rate, cost saved, latency): run on an EC2 instance (Session Manager):
  `aws s3 cp s3://<bucket>/code/experiment.py . && source ~/venv/bin/activate && python experiment.py 2>&1 | tee run.log`
  Results are written to `results/` and to `s3://<bucket>/results/`. The reported run was made on instance
  `i-03d02d610962cc4f2` (c7i-flex.large, eu-north-1a); its console output is `results/run.log`.
  Hit rates and error rates are deterministic (seed 42); latency and cost vary slightly between runs because
  they come from 100 live Bedrock calls.
- Live demo: `curl -c jar -b jar -X POST http://<alb-dns>/query -H "Content-Type: application/json" -d '{"prompt":"what is a cache"}'`,
  then a paraphrase with the same cookie jar (`-c jar -b jar` keeps the client on one instance because of target group
  stickiness); `curl -c jar -b jar http://<alb-dns>/stats` shows hits and misses.
- Scaling test: edit the `URL` in `load2.py` to the ALB DNS name and run `python load2.py | tee load_test.log` (about 20 minutes).

## Results
### Scaling under load (18 Dec 2026, UTC)
`load2.py`: 150 threads for 20 minutes against the ALB. 83,045 successful requests, 74 errors (0.09%), as printed by the load generator.

| Time (UTC) | Event | Trigger |
|---|---|---|
| 17:24 | 2 -> 3 instances | `TargetTracking-semcache-asg-AlarmHigh` |
| 17:26 | 3 -> 4 instances | `TargetTracking-semcache-asg-AlarmHigh` |
| 17:56 | 4 -> 3 instances | `TargetTracking-semcache-asg-AlarmLow` |
| 18:02 | 3 -> 2 instances | `TargetTracking-semcache-asg-AlarmLow` |

Peak average CPU was 86.69%. Target response time rose to about 4.7 s while the two initial instances were
saturated and recovered once the group reached 4 instances. Evidence: `screenshots/16-asg-scaling-activity.png`
(Auto Scaling activity history) and `screenshots/17-dashboard-load-test.png` (CloudWatch dashboard, 17:00-18:30 UTC).
The `SemCache` application metrics (HitRate, CostSavedUSD) are not present in that window; they are shown in
`screenshots/04-cloudwatch-dashboard.png`.

### Threshold sweep
5,000 QQP pairs, 100 real Amazon Nova Lite calls, seed 42, run on EC2 (files in `results/`):

| Threshold | Hit rate | Error rate among hits | Cost saved | Avg latency |
|---|---|---|---|---|
| 0.70 | 62.2% | 54.8% | 62.2% | 0.37 s |
| 0.80 | 45.4% | 46.7% | 45.4% | 0.54 s |
| 0.85 (deployed) | 34.7% | 42.5% | 34.7% | 0.64 s |
| 0.90 | 23.7% | 36.1% | 23.7% | 0.75 s |
| 0.95 | 11.4% | 30.1% | 11.4% | 0.86 s |

Baseline (no cache): 0.97 s per call. Exact-match cache: 1.28% hit rate on the same 5,000 pairs
(`results/run_config.json`). A cache lookup takes about 9.7 ms. Raising the threshold lowers the error rate but
also the savings. Cost saved equals the hit rate by construction: every call costs the same average amount
(measured on the 100 live calls), so each hit saves exactly one call. The error metric is conservative: a hit
counts as correct only if it matched its own QQP pair and that pair is labelled duplicate, so hits on
non-duplicate pairs always count as wrong. See the report for the interpretation.

## Limitations
Each instance keeps its own in-memory cache, so a paraphrase can miss if the load balancer sends it
to a different instance. Target group stickiness keeps one client on one instance, which makes demos consistent but
does not share the cache between instances. A shared cache (for example ElastiCache) is future work.

## Evidence index (`screenshots/`)
| Criterion | Files |
|---|---|
| B2 compute | `13-ec2-instances-runnin`, `15-experiment-on-ec2`, `18-ami`, `19-launch-template`, `20-ebs-volume` |
| B3 storage | `09-s3-bucket-settings`, `10a-s3-versioning`, `10a-s3-encryption`, `10b-s3-layout` |
| B4 IAM | `01-iam-semcache-access-policy`, `02-iam-least-privilege-curl-test`, `03-iam-users`, `22-iam-role-permissions`, `23-iam-users-permissions*` |
| B5 networking | `11-vpc-resource-map`, `12-security-group-app`, `12b-security-group-alb`, `13-route-table-private` |
| B6 scalability | `07-asg-instance-refresh`, `08-target-group-healthy`, `14-alb`, `14b-alb-listener`, `16-asg-scaling-activity`, `17-dashboard-load-test`|
| B7 monitoring | `04-cloudwatch-dashboard`, `05-cloudwatch-logs`, `05b-cloudwatch-log-streams-after-refresh`, `06-cloudwatch-alarm`, `21-sns-subscription` |