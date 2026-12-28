FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 POWERSTATEBENCH_DATA=/data
WORKDIR /app
COPY requirements-docker.txt .
RUN python -m pip install --no-cache-dir -r requirements-docker.txt
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation . && python -m pip check && chmod -R go-w /app
USER 65534:65534
ENTRYPOINT ["powerstatebench"]
CMD ["list"]
