# Hugging Face Docker Space for the demo (app.py): Streamlit on port 7860, Stockfish from Debian,
# CPU-only PyTorch, the fine-tuned Flan-T5 downloaded from the Hub (demo.hub_model_id) at build time.
# The Space repository is assembled by space/stage.sh (this file becomes its Dockerfile).
FROM python:3.13-slim-trixie

# Stockfish from Debian trixie: version 17.1 (package 17-1), in /usr/games. The dataset features were computed with
# Stockfish 19, so a few evaluations can differ slightly (see the Space README).
RUN apt-get update \
 && apt-get install -y --no-install-recommends stockfish \
 && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000: a home for it, with the Hugging Face cache inside.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:/usr/games:${PATH}" \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    DEMO_DEVICE=cpu
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
# torch: the CPU build (no CUDA libraries); the rest: what the app imports (no notebooks,
# plotting, dataset download, BERTScore or tests)
RUN pip install --no-cache-dir --user torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && grep -vE "^(torch( @|==)|(jupyter|ipykernel|nbconvert|matplotlib|datasets|bert-score|pytest)==)" requirements.txt > /tmp/requirements-demo.txt \
 && pip install --no-cache-dir --user -r /tmp/requirements-demo.txt

COPY --chown=user configs/ configs/
COPY --chown=user src/ src/
COPY --chown=user app.py .
COPY --chown=user .streamlit/ .streamlit/

# Download the checkpoint once, into the image (the first visitor does not wait for it).
RUN python -c "import yaml; from src.demo import hub_folder; \
print(hub_folder(yaml.safe_load(open('configs/config.yaml'))['demo']['hub_model_id']))"

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
