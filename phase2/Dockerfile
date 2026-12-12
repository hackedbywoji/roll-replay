# CPU inference image for the BJJ position classifier.
# Training is NOT done in Docker (Colab has the GPU); this image proves the
# inference path is reproducible and shippable.
#
# Build from phase2/:
#   docker build -t bjj-classifier .
#   docker run -p 7860:7860 bjj-classifier
# The trained weights go in weights/best.pt (downloaded from the Hugging Face
# Hub or copied from a training run). Without them the demo still starts;
# on the first prediction it tries the Hugging Face Hub and, if that fails,
# shows a clear error in the UI instead of serving a random model.
FROM python:3.12-slim

WORKDIR /app

# CPU torch first: pip must see torch as already satisfied when it then
# installs requirements.txt (otherwise it would pull the CUDA wheel).
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY weights/ ./weights/

ENV PYTHONPATH=/app/src
ENV BJJ_CHECKPOINT=/app/weights/best.pt

EXPOSE 7860

CMD ["python", "app/app.py"]
