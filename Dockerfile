FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models GRADIO_SERVER_NAME=0.0.0.0

# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

COPY . .
EXPOSE 7860
# re-index on start (~5 s for 129 articles) so the index can never be stale
CMD ["sh", "-c", "python src/index.py && python src/app.py"]
