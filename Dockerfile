FROM scratch AS cpu_wheel
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/smaas \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /opt/smaas
COPY requirements.txt ./
RUN --mount=type=bind,from=cpu_wheel,source=/,target=/wheelhouse,ro \
    if [ -f /wheelhouse/torch-2.7.1+cpu-cp311-cp311-manylinux_2_28_x86_64.whl ]; then \
        echo "a1684793e352f03fa14f78857e55d65de4ada8405ded1da2bf4f452179c4b779  /wheelhouse/torch-2.7.1+cpu-cp311-cp311-manylinux_2_28_x86_64.whl" | sha256sum -c - \
        && python -m pip install --no-cache-dir /wheelhouse/torch-2.7.1+cpu-cp311-cp311-manylinux_2_28_x86_64.whl; \
    else \
        python -m pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu; \
    fi \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && useradd --uid 10001 --create-home smaas \
    && mkdir -p /results \
    && chown 10001:10001 /results

COPY dynamics.py model.py mpi_sweep.py native_bindings.py slurm_job.py run.py ./

USER 10001:10001
ENTRYPOINT ["python", "/opt/smaas/run.py"]
CMD ["--device", "cpu", "--work-dir", "/results"]
