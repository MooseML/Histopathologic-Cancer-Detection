ARG BASE=tensorflow/tensorflow:2.13.0-gpu
FROM ${BASE}

# the base image has Python 3.8, and the pinned packages need 3.9
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3.9 python3.9-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3.9 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt requirements-dev.txt /tmp/
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r /tmp/requirements-dev.txt

WORKDIR /workspace
