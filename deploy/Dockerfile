# Build only from a clean, extracted deployment tarball with SHA256SUMS.
# Supply an approved, digest-pinned CUDA development image with the listed tools.
ARG QY_BASE_IMAGE
FROM ${QY_BASE_IMAGE}
USER root
WORKDIR /opt/qiyuan
RUN mkdir -p /opt/qiyuan /home/qiyuan && chown 10001:10001 /opt/qiyuan /home/qiyuan
ENV HOME=/home/qiyuan PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY --chown=10001:10001 *.py *.sh requirements.txt SHA256SUMS ./
COPY --chown=10001:10001 deploy/ ./deploy/
USER 10001:10001
ARG QY_CUDA_ARCH
ARG QY_BUILD_JOBS=4
RUN test -n "$QY_CUDA_ARCH" && python3 deploy/preflight.py check --release && \
    CUDAARCHS="$QY_CUDA_ARCH" QY_BUILD_JOBS="$QY_BUILD_JOBS" ./install.sh --build-core
ENV QY_ISOLATED=1 QY_MODEL_PATH=/models/Qwen3.8-27B QY_MODEL_ID=Qwen3.8-27B HF_HUB_OFFLINE=1
CMD ["./start_model.sh"]
