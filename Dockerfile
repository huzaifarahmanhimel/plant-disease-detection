# Works on Hugging Face Spaces (Docker SDK), Render and any Docker host.
FROM python:3.11-slim

# Hugging Face Spaces runs the container as user 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    MPLCONFIGDIR=/tmp/matplotlib \
    GRADIO_ANALYTICS_ENABLED=False \
    PYTHONUNBUFFERED=1 \
    PORT=7860
WORKDIR /app

# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN mkdir -p models reports && chown -R user /app
USER user

EXPOSE 7860
# app.py downloads models/best_model.pt on first start if it is missing (see MODEL_URL in config.py)
CMD ["sh", "-c", "python app.py --host 0.0.0.0 --port ${PORT}"]
