# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV DEBIAN_FRONTEND=noninteractive UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1 UV_HTTP_TIMEOUT=480 UV_HTTP_RETRIES=5
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git cmake pkg-config ca-certificates && rm -rf /var/lib/apt/lists/*
RUN uv python install 3.11.18 && for e in api dabai mediapipe pyworker; do uv venv --python 3.11.18 /venv/$e || exit 1; done
COPY requirements.*.txt /locks/
WORKDIR /locks
RUN uv pip install --no-deps --python /venv/api/bin/python -r requirements.api.lock.txt && \
    uv pip install --no-deps --python /venv/mediapipe/bin/python -r requirements.mediapipe.lock.txt && \
    uv pip install --no-deps --python /venv/pyworker/bin/python -r requirements.worker.txt
RUN P=/venv/dabai/bin/python && grep -Ev '^(torch==|torchvision==|torchaudio==|insightface==|llama-cpp-python==|.*git\+)' requirements.dabai.lock.txt > core && \
    grep 'git+' requirements.dabai.lock.txt > gitdeps && \
    uv pip install --python $P --no-deps -r core -r requirements.main.lock.txt && \
    uv pip install --python $P --no-deps --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 && \
    uv pip install --python $P --no-deps -r gitdeps && \
    uv pip install --python $P --no-deps --no-build-isolation insightface==0.7.3
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs CMAKE_BUILD_PARALLEL_LEVEL=3 CUDACXX=/usr/local/cuda/bin/nvcc \
    CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF" \
    uv pip install --python /venv/dabai/bin/python --target /opt/llama_cuda --no-deps llama-cpp-python==0.3.35
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends rsync openssh-client ffmpeg libgl1 libglib2.0-0 libsndfile1 libgomp1 tini procps ca-certificates curl fonts-dejavu-core fonts-noto-core fonts-noto-cjk gcc libc6-dev && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt /opt
COPY --from=build /venv /venv
ENV PATH="/venv/dabai/bin:${PATH}" PYTHONPATH="/opt/llama_cuda" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN python -c "import torch,cv2,pynvml; assert torch.version.cuda=='12.8'" && /venv/api/bin/python -c 'import uvicorn,fastapi' && /venv/pyworker/bin/python -c 'from vastai import WorkerConfig' && /venv/mediapipe/bin/python -c 'import mediapipe'
CMD ["/bin/bash"]
