FROM pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime

ENV COQUI_TOS_AGREED=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app/

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages \
    "coqui-tts[codec]" torchaudio pyworld transformers safetensors pyarrow \
    huggingface_hub soundfile scipy tqdm matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*

ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

COPY . .

CMD ["python", "train.py"]
