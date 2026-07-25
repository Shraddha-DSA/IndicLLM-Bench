<div align="center">

# IndicLLM-Bench

### A Modular Benchmarking Framework for Evaluating Large Language Models on Indic NLP Tasks

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()
[![Status](https://img.shields.io/badge/Status-Active-success.svg)]()
[![Version](https://img.shields.io/badge/Version-v1.0.0-orange.svg)]()

</div>

---

## Overview

**IndicLLM-Bench** is an extensible benchmarking framework designed to evaluate Large Language Models (LLMs) on Indic language tasks.

It provides a modular architecture that allows developers and researchers to benchmark multiple models across multiple datasets, compute evaluation metrics, and automatically generate reports and leaderboards.

The framework is configuration-driven, making it easy to add new models, datasets, tasks, and evaluation metrics without modifying the core codebase.

---

## Features

- Multi-Model Benchmarking
- Multi-Dataset Evaluation
- Configuration-Driven Pipeline
- Registry-Based Plugin Architecture
- Hugging Face Model Support
- BLEU, ROUGE, Accuracy & Exact Match Metrics
- Markdown & HTML Report Generation
- Automatic Leaderboard Generation
- Easily Extendable Components

---

## Architecture

```
benchmark.yaml
        │
        ▼
 Config Loader
        │
        ▼
   Benchmark
        │
        ▼
   Experiment
        │
 ┌──────┼────────┐
 ▼      ▼        ▼
Dataset Task   Model
        │
        ▼
 Prediction
        │
        ▼
 Evaluator
        │
        ▼
 Metrics
        │
        ▼
Reports & Leaderboard
```

---

## Project Structure

```text
IndicLLM-Bench/
│
├── benchmark/
│   ├── cli.py
│   ├── benchmark.py
│   │
│   ├── core/
│   ├── datasets/
│   ├── evaluators/
│   ├── metrics/
│   ├── models/
│   ├── reports/
│   ├── registry/
│   ├── tasks/
│   └── utils/
│
├── configs/
│
├── data/
│
├── outputs/
│
├── requirements.txt
│
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/Shraddha-DSA/IndicLLM-Bench.git

cd IndicLLM-Bench
```

Create virtual environment

```bash
python -m venv .venv
```

Activate

Windows

```bash
.venv\Scripts\activate
```

Linux / Mac

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Edit

```
configs/benchmark.yaml
```

Example

```yaml
models:
  - runner: qwen
    model_id: Qwen/Qwen2.5-0.5B-Instruct

datasets:
  - name: local_translation
    params:
      path: data/sample_translation.json

task: translation

metrics:
  - bleu
  - rouge

generation:
  max_new_tokens: 128
  temperature: 0.0
  top_p: 1.0
  do_sample: false

output_dir: outputs
device: auto
```

---

## Running the Benchmark

```bash
python -m benchmark.cli --config configs/benchmark.yaml
```

---

## Output

Each benchmark run generates:

```
outputs/

└── run_xxxxx/
      │
      ├── predictions.json
      ├── metrics.json
      ├── report.md
      ├── report.html
      └── leaderboard.csv
```

---

## Extending the Framework

## Add a New Model

Create a new runner inside

```
benchmark/models/
```

Register it

```python
@register_model("my_model")
class MyModelRunner(BaseRunner):
    ...
```

---

## Add a New Dataset

Create a loader

```
benchmark/datasets/
```

Register it

```python
@register_dataset("my_dataset")
class MyDataset(BaseDataset):
    ...
```

---

## Add a New Metric

Create

```
benchmark/metrics/
```

Register

```python
@register_metric("my_metric")
class MyMetric(BaseMetric):
    ...
```

---

## Add a New Task

Create

```
benchmark/tasks/
```

Register

```python
@register_task("my_task")
class MyTask(BaseTask):
    ...
```

---

## Current Metrics

- BLEU
- ROUGE
- Accuracy
- Exact Match

---

## Roadmap

- [x] Modular Architecture
- [x] Registry Pattern
- [x] Multi-Model Benchmarking
- [x] Multi-Dataset Benchmarking
- [x] Report Generation
- [x] Leaderboard Generation
- [ ] Hugging Face Dataset Integration
- [ ] OpenAI / Gemini Runners
- [ ] RAG Evaluation
- [ ] LLM-as-a-Judge
- [ ] Safety & Toxicity Metrics
- [ ] Interactive Dashboard

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature/my-feature
```

3. Commit your changes

```bash
git commit -m "feat: add awesome feature"
```

4. Push your branch

```bash
git push origin feature/my-feature
```

5. Open a Pull Request

---

## 📜 License

This project is licensed under the MIT License.

---

## Author

**Shraddha Tiwari**

AI/ML Engineer | Backend Developer | Open Source Contributor

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
