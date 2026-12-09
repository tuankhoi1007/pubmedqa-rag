# Hugging Face Docker Space. Live PubMed only: no FAISS index.
# Python 3.10, CPU torch, non-root user 1000, port 7860.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    HF_HUB_CACHE=/home/user/.cache/huggingface/hub \
    TRANSFORMERS_CACHE=/home/user/.cache/huggingface/hub \
    RAG_DEVICE=cpu \
    RAG_RETRIEVER=live \
    RAG_RERANKER=medcpt \
    RAG_DAILY_LLM_CAP=200 \
    RAG_IP_HOURLY_CAP=10

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
        ".[api,ui]" \
        "numpy==2.2.6" \
        "transformers==5.20.2" \
        "huggingface_hub==2.4.0" \
    && python -c "import numpy, torch, transformers, huggingface_hub; version=torch.__version__; assert version.startswith('2.14.1') and '+cpu' in version, version; assert numpy.__version__=='2.2.6'; assert transformers.__version__=='5.20.2'; assert huggingface_hub.__version__=='2.4.0'" \
    && chown -R user:user /app /home/user

USER user

# Same revision MedCPTReranker loads, so startup reads this cache.
RUN python -c "import os; os.environ.setdefault('DISABLE_SAFETENSORS_CONVERSION','1'); os.environ.setdefault('HF_HUB_DISABLE_XET','1'); import torch; from transformers import AutoModelForSequenceClassification, AutoTokenizer; mid='ncbi/MedCPT-Cross-Encoder'; rev='71caf65d4927987813984f54c284405a13fcca49'; AutoTokenizer.from_pretrained(mid, revision=rev); model=AutoModelForSequenceClassification.from_pretrained(mid, revision=rev, dtype=torch.float32); observed=getattr(model.config, '_commit_hash', None); assert observed in (None, rev), observed"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 7860
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
