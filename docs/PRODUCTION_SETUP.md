# FactIndic Production Setup Guide

## 1. Requirements
- Python `>=3.10` (verified on Python `3.11.17`)
- NVIDIA GPU with `>=6 GB` VRAM (verified on RTX 4050 6 GB Laptop GPU) or CPU fallback (`deterministic` / `cpu` mode)
- Pinned dependencies in [requirements-prod.txt](file:///home/parth/ak/temp_project_nlp/requirements-prod.txt) and [pyproject.toml](file:///home/parth/ak/temp_project_nlp/pyproject.toml)

## 2. Clean Environment Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-prod.txt
pip install -e .
```

## 3. Configuration
Production settings live in [configs/production/production.yaml](file:///home/parth/ak/temp_project_nlp/configs/production/production.yaml), validated at startup by `load_production_config()` ([configuration.py](file:///home/parth/ak/temp_project_nlp/src/factindic/runtime/configuration.py)):
- **Pinned Generator:** `LiquidAI/LFM3-1.7B` (`revision: 1da06bec6a81`)
- **Pinned NLI Verifier:** `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` (`revision: 0a71e92a985b6e1ad1828cf67ce9c459639c1dca`)
- Environment overrides (no secrets): see [.env.example](file:///home/parth/ak/temp_project_nlp/.env.example).

## 4. Model Cache & Offline Deployment
To pre-download pinned revisions before going offline:
```bash
python -c "from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification; \
AutoTokenizer.from_pretrained('LiquidAI/LFM3-1.7B', revision='1da06bec6a81', trust_remote_code=True); \
AutoModelForCausalLM.from_pretrained('LiquidAI/LFM3-1.7B', revision='1da06bec6a81', trust_remote_code=True); \
AutoTokenizer.from_pretrained('MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli', revision='0a71e92a985b6e1ad1828cf67ce9c459639c1dca'); \
AutoModelForSequenceClassification.from_pretrained('MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli', revision='0a71e92a985b6e1ad1828cf67ce9c459639c1dca')"
```
Then run strictly offline (`local_files_only=True`):
```bash
FACTINDIC_OFFLINE=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src python scripts/run_factindic_web.py --host 127.0.0.1 --port 8000
```

## 5. Standard Startup Command
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src python scripts/run_factindic_web.py --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in a browser or query the REST API.
