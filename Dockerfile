FROM ghcr.io/astral-sh/uv:0.12.9-python3.14-trixie-slim@sha256:534fc12aa1797528813e0528cb1963550aebb613ac0879e2120fca63522655b2

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl perl libwww-perl xz-utils fontconfig ghostscript \
    && rm -rf /var/lib/apt/lists/*

# Fixed TeX snapshot; let the installer choose the native Linux architecture.
ARG TEXLIVE_REPOSITORY=https://texlive.info/tlnet-archive/2026/10/08/tlnet
RUN mkdir /tmp/install-tl \
    && curl -fL "$TEXLIVE_REPOSITORY/install-tl-unx.tar.gz" -o /tmp/install-tl.tar.gz \
    && tar -xzf /tmp/install-tl.tar.gz -C /tmp/install-tl --strip-components=1 \
    && /tmp/install-tl/install-tl --no-interaction --scheme=full \
        --no-doc-install --no-src-install --texdir=/usr/local/texlive/2026 \
        --repository="$TEXLIVE_REPOSITORY" \
    && ln -s /usr/local/texlive/2026/bin/* /opt/texlive-bin \
    && rm -rf /tmp/install-tl /tmp/install-tl.tar.gz

ENV PATH="/opt/groundtex/.venv/bin:/opt/texlive-bin:$PATH"

# r78219 predates the broken Greek ActualText mapping (Omega becomes a newline
# in r79442). Install just this package from a local archive: tlmgr refuses an
# older full repository after an update.
RUN curl -fL https://texlive.info/tlnet-archive/2026/05/01/tlnet/archive/luamml.tar.xz \
        -o /tmp/luamml.tar.xz \
    && tlmgr install --file --reinstall /tmp/luamml.tar.xz \
    && rm /tmp/luamml.tar.xz

WORKDIR /opt/groundtex
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache --no-install-project
COPY groundtex/ groundtex/
RUN uv sync --frozen --no-dev --no-cache

RUN useradd --create-home --uid 1000 groundtex
USER groundtex
# Writable even when docker run --user overrides the default uid on Linux.
ENV TEXMFVAR=/tmp/texmf-var TEXMFCONFIG=/tmp/texmf-config
CMD ["groundtex", "--help"]
