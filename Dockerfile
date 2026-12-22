# syntax=docker/dockerfile:1
# Experimental linux/amd64 runtime only. Never include a private release or keys.
FROM ghcr.io/romadovairina/dabai-ls-runtime@sha256:f342617c088c0c310589f8eb3511832adbfc79b629a1e5bcf7967e0919c47f49 AS existing
FROM existing AS split
RUN set -eu; mkdir /parts; \
    find /venv -type f -print0 | xargs -0 sha256sum > /parts/venv.sha256; \
    cd /venv/dabai/lib/python3.11/site-packages; \
    for lib in cublas cudnn cusparse cufft; do mv "nvidia/$lib" "/parts/$lib"; done; \
    mv torch nvidia /parts/; mv /venv/api /venv/mediapipe /venv/pyworker /parts/
FROM nvidia/cuda:12.8.1-base-ubuntu24.04@sha256:e711c99333fdfe8ae1e677b4972be6c5021f0128a1d31f775c7e58d88921b6a9
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends rsync openssh-client ffmpeg libgl1 libglib2.0-0 libsndfile1 libgomp1 tini procps ca-certificates curl fonts-dejavu-core fonts-noto-core fonts-noto-cjk gcc libc6-dev && rm -rf /var/lib/apt/lists/*
COPY --from=existing /opt /opt
COPY --from=split /venv /venv
COPY --from=split /parts/torch /venv/dabai/lib/python3.11/site-packages/torch
COPY --from=split /parts/nvidia /venv/dabai/lib/python3.11/site-packages/nvidia
COPY --from=split /parts/cublas /venv/dabai/lib/python3.11/site-packages/nvidia/cublas
COPY --from=split /parts/cudnn /venv/dabai/lib/python3.11/site-packages/nvidia/cudnn
COPY --from=split /parts/cusparse /venv/dabai/lib/python3.11/site-packages/nvidia/cusparse
COPY --from=split /parts/cufft /venv/dabai/lib/python3.11/site-packages/nvidia/cufft
COPY --from=split /parts/api /venv/api
COPY --from=split /parts/mediapipe /venv/mediapipe
COPY --from=split /parts/pyworker /venv/pyworker
RUN --mount=from=split,source=/parts/venv.sha256,target=/tmp/venv.sha256,ro sha256sum --quiet -c /tmp/venv.sha256
ENV PATH="/venv/dabai/bin:${PATH}" PYTHONPATH="/opt/llama_cuda" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Register wheel libraries for llama.cpp and ONNX, which can run before torch.
RUN set -eu; for dir in /venv/dabai/lib/python3.11/site-packages/nvidia/*/lib; do test -d "$dir"; echo "$dir"; done >/etc/ld.so.conf.d/00-dabai-cu128.conf; ldconfig; \
    python -c "import ctypes; [ctypes.CDLL(x) for x in ('libcublas.so.12','libcudnn.so.9','libcufft.so.11','libcusparse.so.12','libcurand.so.10','libnvrtc.so.12')]" && \
    python -c "import torch,cv2,pynvml,onnxruntime; assert torch.version.cuda=='12.8' and torch.backends.cudnn.is_available() and 'CUDAExecutionProvider' in onnxruntime.get_available_providers()" && \
    /venv/api/bin/python -c 'import uvicorn,fastapi' && /venv/pyworker/bin/python -c 'from vastai import WorkerConfig' && /venv/mediapipe/bin/python -c 'import mediapipe'
# Only driver libraries are supplied by the GPU host.
RUN set -eu; for obj in /opt/llama_cuda/llama_cpp/lib/libggml-cuda.so /venv/dabai/lib/python3.11/site-packages/onnxruntime/capi/libonnxruntime_providers_cuda.so; do \
    test -s "$obj"; deps="$(LD_LIBRARY_PATH="/opt/llama_cuda/llama_cpp/lib:${LD_LIBRARY_PATH}" ldd "$obj")"; if echo "$deps" | grep 'not found' | grep -Ev 'lib(cuda|nvidia-ml)\.so\.1 '; then exit 1; fi; done
CMD ["/bin/bash"]
