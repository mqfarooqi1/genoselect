# Python with genoselect preinstalled.
#
# Run:  docker run --rm -it ghcr.io/mqfarooqi1/genoselect
FROM python:3.12-slim

LABEL org.opencontainers.image.title="genoselect"
LABEL org.opencontainers.image.description="Python with genoselect preinstalled: scikit-learn-compatible genomic prediction and selection (GBLUP, machine learning, stacked ensemble)."
LABEL org.opencontainers.image.source="https://github.com/mqfarooqi1/genoselect"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /build
COPY . /build
RUN pip install --no-cache-dir . matplotlib \
    && python -c "import genoselect as gs; p = gs.simulate_population(n=40, m=80, seed=1); f = gs.GBLUP().fit(p.geno, p.pheno); print('genoselect', gs.__version__, 'h2 =', round(f.h2_, 3))" \
    && rm -rf /build/*

WORKDIR /work
CMD ["python"]
