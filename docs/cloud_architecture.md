# Cloud Architecture

## Project
Semantic Caching for Reducing Cost and Latency in Cloud-Hosted LLM Applications

## Architecture Type
Hybrid Local and AWS Cloud Prototype

## 1. Local Development Environment
- QQP dataset preprocessing.
- Sentence Transformer model: all-MiniLM-L6-v2.
- Generation of 384-dimensional normalized embeddings.
- Export of 10,000 question-pair embeddings.

## 2. Amazon S3
Bucket: semantic-caching-raneen-1797175322

Stored objects:
- dataset/qqp_train.csv
- dataset/qqp_validation.csv
- embeddings/cloud_embeddings_10k.npz
- results/cloud_dataset_validation.txt
- results/cloud_threshold_comparison.csv
- results/cloud_baseline_comparison.csv

## 3. Amazon EC2
- Platform: Amazon Linux 2023
- Region: us-east-1
- Python 3 with NumPy
- Loads the uploaded embeddings.
- Calculates cosine similarity.
- Evaluates thresholds from 0.70 to 0.90.
- Compares baseline calls with estimated cache-assisted calls.

## 4. Evaluation Outputs
- Hit rate
- Precision
- Recall
- False-hit rate
- Baseline versus cache-assisted call estimates

## 5. Important Implementation Limitation
Embeddings were generated in the local development environment
because the EC2 environment could not access the required external
package repositories.

The embeddings were uploaded to Amazon S3 and processed on EC2.
Therefore, this is a hybrid cloud prototype, not a fully cloud-hosted
embedding-generation pipeline.

No live LLM API was integrated. Actual API cost and end-to-end
latency savings have not yet been measured.
