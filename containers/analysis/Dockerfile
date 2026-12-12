FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS wheels
RUN python -m pip install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: \
    --target /numeric numpy==2.2.6 scipy==1.15.3

FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
RUN rm -rf /usr/local/lib/python3.12/site-packages/* /usr/local/bin/pip* /usr/lib/python3/dist-packages
COPY --from=wheels /numeric /usr/local/lib/python3.12/site-packages
COPY supervisor.py /opt/analysis/supervisor.py
RUN chmod 0700 /opt/analysis
LABEL org.organon.analysis-worker="1"
