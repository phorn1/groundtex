# Dataset build

`groundtex dataset` converts a fixed stream of arXiv papers, on one or
several machines. It needs Docker and the pipeline image under the tag
`groundtex:dataset`:

```sh
docker build -t groundtex:dataset .
```

## The stream

The stream is a fixed paper order: the given month ranges in order, each
month by arXiv id, only papers under CC BY, CC BY-SA, CC0 or a public-domain
dedication. Metadata and sources come from one pinned revision of the
Hugging Face dataset
[secemp9/arxiv-complete](https://huggingface.co/datasets/secemp9/arxiv-complete),
a snapshot of arXiv with one source package per paper, often the first
version. The released dataset uses this stream:

```sh
uv run --group dataset groundtex dataset plan \
    --months 2511-2403 2601-2607 2402-0704 \
    --revision cee894837962fede5612cccf2a4c7cacf49b4c3a
```

## Converting

One machine, the download host, fetches the snapshot's source shards in
stream order and writes each paper's files to `eprints/<id>.tar.gz`. The
stream is cut into blocks of 100 papers. A machine claims the next block
whose sources are ready, converts each paper in a container of its own
(compile timeout 600 s) and marks the block done, so machines can join or
leave at any time.

```sh
uv run --group dataset groundtex dataset start --jobs 64       # download host
uv run --group dataset groundtex dataset start --host HOST     # further machines
uv run --group dataset groundtex dataset status
uv run --group dataset groundtex dataset stop [--finish]
```

`start` runs in the background, `run` in the foreground. A further machine
needs SSH access to the download host without a password prompt and the
data directory at the same path relative to the home directory. It copies
the e-prints of its blocks from there and its results back. `release HOST`
on the download host frees the unfinished blocks of a machine that left.

The data directory is `~/groundtex-data/stream` (`STREAM_DATA` overrides
it); the docstring of `groundtex/dataset_pipeline.py` lists its files. A paper with a report in
`papers/<id>/` is done. Papers interrupted by `stop` have none and run
again. A paper without `.tex` sources or absent from the snapshot is
skipped.

## Export

The successful papers, in arXiv id order from the oldest to the newest, as
[WebDataset](https://huggingface.co/docs/hub/en/datasets-webdataset) TAR
shards of 500 papers, plus `metadata.jsonl` and `summary.json`:

```sh
uv run --group dataset groundtex dataset export --output <export-dir>
```

Each paper contributes three files with a shared prefix:

```text
2403.00001/groundtex.pdf
2403.00001/groundtex.extraction.json
2403.00001/groundtex.metadata.json
```

The metadata holds arXiv ID, title, authors, license, categories,
submission date and source URL.
