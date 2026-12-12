# CPU image for the Roll Replay clip demo (video in, position timeline out).
# Training is NOT done in Docker; this image proves the inference path is
# reproducible and shippable.
#
# Build from phase2/:
#   docker build -t bjj-clip-demo .
#   docker run -p 7860:7860 bjj-clip-demo
# The release weights (*.pt) are excluded by .dockerignore: the app reads
# them from release/ when mounted (-v $PWD/release:/app/release) or
# downloads them from the Hugging Face Hub repo in BJJ_HF_REPO (pin
# BJJ_HF_REVISION). Without them the demo still starts and shows a clear
# error on the first analysis instead of serving a random model.
FROM python:3.12-slim

WORKDIR /app

# CPU torch first: pip must see torch as already satisfied when it then
# installs the requirements (otherwise it would pull the CUDA wheel).
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY requirements.txt .
COPY app/requirements.txt app-requirements.txt
RUN pip install --no-cache-dir -r requirements.txt -r app-requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY release/ ./release/

ENV PYTHONPATH=/app/src

EXPOSE 7860

CMD ["python", "app/app.py"]
