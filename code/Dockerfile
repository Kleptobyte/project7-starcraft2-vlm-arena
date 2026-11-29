FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG UV_VERSION=0.11.7
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates python3.10 python3.10-venv python3-pip \
    gcc libc6-dev libosmesa6 libstdc++6 libgomp1 \
    libglib2.0-0 libx11-6 libxext6 libsm6 libice6 \
    && rm -rf /var/lib/apt/lists/*
RUN python3.10 -m pip install --no-cache-dir "uv==${UV_VERSION}"

ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
WORKDIR /opt/dependencies
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --python /usr/bin/python3.10

# SC2's misaligned mutex workaround is compiled from pinned source. EGL must
# remain absent so PySC2 selects the installed OSMesa software renderer.
COPY third_party/alignmutex/ /opt/compat/source/
COPY scripts/alignmutex-test.c /opt/compat/alignmutex-test.c
RUN cd /opt/compat/source \
    && echo 'a00acfd0288c636d7bd7e8aeb37768afdfe7b29c7e135ea931a0b1489e4c03dd  alignmutex.c' | sha256sum --check - \
    && gcc -O2 -Wall -Wextra -shared -fPIC -o /opt/compat/alignmutex.so alignmutex.c -ldl -lpthread \
    && gcc -O2 -Wall -Wextra -o /opt/compat/alignmutex-test /opt/compat/alignmutex-test.c -lpthread \
    && LD_PRELOAD=/opt/compat/alignmutex.so /opt/compat/alignmutex-test \
    && test -f /usr/lib/x86_64-linux-gnu/libOSMesa.so.8 \
    && ! ldconfig -p | grep -q 'libEGL\.so'

COPY scripts/container-entrypoint /usr/local/bin/sc2-container-entrypoint
RUN chmod 755 /usr/local/bin/sc2-container-entrypoint
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/arena:/workspace/arena \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    SC2PATH=/opt/sc2 SC2_USE_ALIGNMUTEX=0 \
    LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu \
    LIBGL_ALWAYS_SOFTWARE=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
WORKDIR /workspace
COPY arena/ ./arena/
COPY bootstrap.py pyproject.toml ./
ENTRYPOINT ["/usr/local/bin/sc2-container-entrypoint"]
CMD ["python", "arena/run_match.py"]
