# Demo app (app.py): Streamlit + Stockfish, models on the CPU.
#   docker build -t chess-commentary-demo .
#   docker run --rm -p 8501:8501 chess-commentary-demo                       # template baseline
#   docker run --rm -p 8501:8501 -v "$PWD/models/flan-t5-base_lr3e-05:/models/run:ro" \
#       -e DEMO_CHECKPOINT=/models/run/best chess-commentary-demo              # a trained run
# then open http://localhost:8501
FROM python:3.13-slim

# Stockfish from Debian (installed in /usr/games). The dataset features were computed with
# Stockfish 19; Debian's version may differ, so a few evaluations can differ slightly.
RUN apt-get update \
 && apt-get install -y --no-install-recommends stockfish \
 && rm -rf /var/lib/apt/lists/*
ENV PATH="/usr/games:${PATH}" \
    PYTHONUNBUFFERED=1 \
    DEMO_DEVICE=cpu

WORKDIR /app
COPY requirements.txt .
# torch: the CPU build (no CUDA libraries); the rest: what the app imports (no notebooks,
# plotting, dataset download or BERTScore)
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && grep -vE "^(torch( @|==)|(jupyter|ipykernel|nbconvert|matplotlib|datasets|bert-score|pytest)==)" requirements.txt > /tmp/requirements-demo.txt \
 && pip install --no-cache-dir -r /tmp/requirements-demo.txt

COPY configs/ configs/
COPY src/ src/
COPY app.py .
COPY .streamlit/ .streamlit/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
