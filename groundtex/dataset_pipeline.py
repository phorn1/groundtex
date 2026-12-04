"""Dataset build: GroundTeX over a fixed stream of arXiv papers, on one or
several machines.

The stream is a fixed paper order: the --months ranges in the given order,
each from its first month to its last, each month in arXiv id order,
only licenses in ALLOWED_LICENSES. Metadata and sources come
from one pinned revision of the Hugging Face dataset secemp9/arxiv-complete,
a snapshot of arXiv (2026-09); it holds one source package per paper without
a version label, often the first version. One machine, the download host,
fetches the dataset's source shards in stream order and writes each stream
paper's files as a tar.gz. The stream is cut into blocks of BLOCK_SIZE
positions. A machine claims the next fully prepared block on the download
host, converts its papers and marks the block done with its page count, so
machines can join or leave at any time. Every paper gets one report next to
its outputs. Data directory (STREAM_DATA, default ~/groundtex-data/stream):

    stream.jsonl              the stream, one paper per line
    stream.summary.json       dataset revision and counts
    shards.json               dataset shards holding the stream, in fetch order
    sources.jsonl             source outcome per paper (ok, no_tex, missing)
    eprints/<id>.tar.gz       sources, never deleted
    papers/<id>/              groundtex.pdf, groundtex.extraction.json,
                              groundtex.report.json, groundtex.worker.log
    claims/<pipeline>/<block>/  host (claiming machine), done (page count)
    logs/                     run.log, sources.log, <pipeline>.log

Usage:
    uv run --group dataset groundtex dataset plan --months 2511-2403 2601-2607 2402-0704
    uv run --group dataset groundtex dataset start [--host DOWNLOAD_HOST] [--jobs 20]
    uv run --group dataset groundtex dataset start --no-sources   (download host, convert only)
    uv run --group dataset groundtex dataset stop [--finish]
    uv run --group dataset groundtex dataset status
    uv run --group dataset groundtex dataset release HOST
    uv run --group dataset groundtex dataset export --output DIR

`start` runs in the background; `run` takes the same options in the
foreground. See docs/dataset.md.

Other pipelines can run over the same stream: a script that imports this
module adds its converters to CONVERTERS and IMAGES and calls main(). A
machine's job slots then go to the pipeline with the fewest pages, so all
pipelines advance at about equal page counts.
"""

import argparse
import bisect
import collections
import datetime
import gzip
import io
import json
import logging
import multiprocessing
import multiprocessing.connection
import os
import pathlib
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import pyarrow.compute as pc  # type: ignore[import-untyped]  # noqa: E402
import pyarrow.parquet as pq  # type: ignore[import-untyped]  # noqa: E402
from huggingface_hub import HfApi, HfFileSystem, hf_hub_url  # noqa: E402

from groundtex.run_report import Crashed, FailureReason, RunReport  # noqa: E402

DATA =pathlib.Path(os.environ.get("STREAM_DATA", pathlib.Path.home() / "groundtex-data" / "stream"))
STREAM = DATA / "stream.jsonl"
SUMMARY = DATA / "stream.summary.json"
SHARDS = DATA / "shards.json"
SOURCES = DATA / "sources.jsonl"
DOWNLOAD_HOST = DATA / "download_host"
SHARD_DIR = DATA / "shards"  # shards being fetched or unpacked
EPRINTS = DATA / "eprints"
PAPERS = DATA / "papers"
CLAIMS = DATA / "claims"
LOGS = DATA / "logs"
PID_FILE = DATA / "run.pid"

DATASET = "secemp9/arxiv-complete"
# License strings as the dataset's metadata spells them.
ALLOWED_LICENSES = {
    "http://creativecommons.org/licenses/by/3.0/",
    "http://creativecommons.org/licenses/by/4.0/",
    "http://creativecommons.org/licenses/by-sa/4.0/",
    "http://creativecommons.org/licenses/publicdomain/",
    "http://creativecommons.org/publicdomain/zero/1.0/",
}
FINAL = ("ok", "no_tex", "missing")  # every paper gets one of these
TEX_SUFFIXES = (".tex", ".ltx")
BLOCK_SIZE = 100
COMPILE_TIMEOUT = 600  # seconds per latexmk run
DELIVERABLES = ("groundtex.pdf", "groundtex.extraction.json")
PAPERS_PER_ARCHIVE = 500  # export
IDLE_PAUSE = 60  # no block ready: wait for sources
UNPACKERS = 2  # shards unpacked at the same time, each in its own process
FETCHERS = 2  # shards downloaded at the same time, sharing --download-rate
STATE_AGE = 60  # seconds between copies of the download host's state
RETRY_PAUSE = 60  # after a failed shard download or connection to the download host
# One shared connection to the download host, kept for 10 minutes after
# its last use; a connection that gets no answer for 2 minutes ends.
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30",
       "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4",
       "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/stream-%C", "-o", "ControlPersist=600"]
CONNECTIONS = 8  # commands at a time on the shared connection (sshd allows 10 sessions)

NEW_STYLE_ID = re.compile(r"^(\d{4})\.\d{4,5}$")
# The command words that start this program: a script that adds pipelines,
# or `groundtex dataset`, whose subcommand main() appends.
PROGRAM = [str(pathlib.Path(sys.argv[0]).resolve())]

log = logging.getLogger("run")
stop = threading.Event()
finishing = threading.Event()  # claim no new blocks, end when the open ones are done


# ─────────── Stream and sources ───────────

def months_between(first: str, last: str) -> list[str]:
    """YYMM strings from first to last, inclusive, backwards or forwards."""
    index = int(first[:2]) * 12 + int(first[2:]) - 1
    end = int(last[:2]) * 12 + int(last[2:]) - 1
    step = 1 if end > index else -1
    return [f"{i // 12:02d}{i % 12 + 1:02d}" for i in range(index, end + step, step)]


def byte_rate(value: str) -> int:
    """argparse type for a rate in curl syntax: bytes/s with an optional K, M or G."""
    match = re.fullmatch(r"(\d+)([KMG]?)", value.upper())
    if not match:
        raise argparse.ArgumentTypeError(f"{value}: expected e.g. 65M")
    return int(match[1]) * 1024 ** "_KMG".index(match[2] or "_")


def month_range(value: str) -> str:
    """argparse type for FIRST-LAST."""
    if not re.fullmatch(r"\d{2}(0[1-9]|1[0-2])-\d{2}(0[1-9]|1[0-2])", value):
        raise argparse.ArgumentTypeError(f"{value}: expected FIRST-LAST, e.g. 2511-2403")
    return value


def index_shards(api: HfApi, fs: HfFileSystem, revision: str, ids: list[str]) -> list[dict]:
    """The source shards holding the stream papers, with their first and last
    paper id, in fetch order (by the first stream position they hold). Shard
    rows are sorted by paper id as strings and never split a paper."""
    files = sorted(api.list_repo_tree(DATASET, repo_type="dataset", path_in_repo="source",
                                      revision=revision, expand=True), key=lambda f: f.path)

    def bounds(file) -> dict:
        with fs.open(f"datasets/{DATASET}@{revision}/{file.path}", "rb") as handle:
            meta = pq.ParquetFile(handle).metadata
        column = meta.schema.names.index("paper_id")
        return {"path": file.path, "size": file.size,
                "first": meta.row_group(0).column(column).statistics.min,
                "last": meta.row_group(meta.num_row_groups - 1).column(column).statistics.max}

    with ThreadPoolExecutor(4) as pool:  # more trips Hugging Face's rate limit
        shards = list(pool.map(bounds, files))
    position = {arxiv_id: n for n, arxiv_id in enumerate(ids)}
    first_position: dict[int, int] = {}
    for arxiv_id, index in zip(ids, assign_shards(shards, ids)):
        if index is not None:
            first_position.setdefault(index, position[arxiv_id])
    return [shards[i] for i in sorted(first_position, key=lambda i: first_position[i])]


def assign_shards(shards: list[dict], ids: list[str]) -> list[int | None]:
    """Index of the shard that holds (or would hold) each id; None past the end."""
    ordered = sorted(range(len(shards)), key=lambda i: shards[i]["last"])
    lasts = [shards[i]["last"] for i in ordered]
    result: list[int | None] = []
    for arxiv_id in ids:
        k = bisect.bisect_left(lasts, arxiv_id)
        result.append(ordered[k] if k < len(ordered) else None)
    return result


def plan(args: argparse.Namespace) -> None:
    if SOURCES.exists() and not args.force:
        sys.exit(f"{SOURCES} exists: a new plan reorders the stream that pipelines "
                 "already follow. Pass --force to replan; sources and results are reused.")
    api, fs = HfApi(), HfFileSystem()
    revision = args.revision or api.dataset_info(DATASET).sha
    if not revision:
        sys.exit(f"no revision for {DATASET}")
    months = [month for span in args.months for month in months_between(*span.split("-"))]
    if len(set(months)) < len(months):
        sys.exit("--months: the ranges overlap")
    wanted = set(months)
    print(f"reading metadata of {DATASET}@{revision[:7]} ...", flush=True)
    with fs.open(f"datasets/{DATASET}@{revision}/metadata/train-00000-of-00001.parquet", "rb") as handle:
        table = pq.read_table(handle, columns=["paper_id", "title", "authors", "license",
                                               "categories", "first_version_date"])
    by_month: dict[str, list[dict]] = collections.defaultdict(list)
    excluded: collections.Counter = collections.Counter()
    for paper in table.to_pylist():
        match = NEW_STYLE_ID.match(paper["paper_id"])
        if not match or match.group(1) not in wanted:
            continue
        if paper["license"] not in ALLOWED_LICENSES:
            excluded[paper["license"] or "missing license"] += 1
            continue
        submitted = paper["first_version_date"]
        by_month[match.group(1)].append({
            "arxiv_id": paper["paper_id"], "title": paper["title"], "authors": paper["authors"],
            "license": paper["license"], "categories": paper["categories"],
            "submitted": submitted.date().isoformat() if submitted else None,
            "month": match.group(1),
        })
    rows = [row for month in months for row in sorted(by_month[month], key=lambda r: r["arxiv_id"])]
    print(f"{len(rows)} papers; indexing source shards ...", flush=True)
    shards = index_shards(api, fs, revision, [row["arxiv_id"] for row in rows])
    DATA.mkdir(parents=True, exist_ok=True)
    part = STREAM.with_name(STREAM.name + ".part")
    with part.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    part.replace(STREAM)
    SHARDS.write_text(json.dumps(shards, indent=1) + "\n")
    summary = {
        "dataset": DATASET, "revision": revision, "months": args.months,
        "papers": len(rows), "shards": len(shards),
        "shard_bytes": sum(shard["size"] for shard in shards),
        "per_month": {month: len(by_month[month]) for month in months},
        "excluded_by_license": dict(excluded),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_month"}, indent=2))


def read_stream() -> list[dict]:
    if not STREAM.exists():
        sys.exit(f"{STREAM} missing; run `plan` first (or start a worker with --host)")
    with STREAM.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_outcomes() -> dict[str, dict]:
    """Source outcome per arXiv id."""
    outcomes: dict[str, dict] = {}
    if SOURCES.exists():
        with SOURCES.open(encoding="utf-8") as sources:
            for line in sources:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # read mid-append: partial last line
                outcomes[entry["id"]] = entry
    return outcomes


def complete_prefix(rows: list[dict], outcomes: dict[str, dict]) -> int:
    """Length of the stream prefix whose sources are all prepared."""
    for position, row in enumerate(rows):
        if outcomes.get(row["arxiv_id"], {}).get("status") not in FINAL:
            return position
    return len(rows)


def write_outcome(log_file, arxiv_id: str, status: str, **fields) -> None:
    """One line of sources.jsonl, written in one call."""
    entry = {"id": arxiv_id, "status": status, **fields,
             "at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")}
    log_file.write(json.dumps(entry) + "\n")
    log_file.flush()


def write_eprint(arxiv_id: str, files: list[tuple[str, bytes]]) -> None:
    """A deterministic tar.gz of one paper's files (sorted, no owner or mtime)."""
    target = EPRINTS / f"{arxiv_id}.tar.gz"
    part = target.with_name(target.name + ".part")
    with part.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path, content in sorted(files):
            info = tarfile.TarInfo(path)
            info.size, info.mode = len(content), 0o644
            tar.addfile(info, io.BytesIO(content))
    part.replace(target)


class SourceFetcher:
    """Fetches the stream's dataset shards in fetch order, FETCHERS at a time
    and one ahead of the unpacking, and writes every stream paper's files to
    eprints/, UNPACKERS shards at a time; a paper absent from its shard is `missing`, one
    without .tex/.ltx `no_tex`."""

    def __init__(self, rows: list[dict], rate: int):
        self.logger = logging.getLogger("sources")
        self.rate = str(rate // FETCHERS)  # bytes/s per download
        self.revision = json.loads(SUMMARY.read_text())["revision"]
        self.shards = json.loads(SHARDS.read_text())
        ids = [row["arxiv_id"] for row in rows]
        self.wanted: dict[str, set[str]] = collections.defaultdict(set)  # shard path -> ids
        self.unplaced = []
        for arxiv_id, index in zip(ids, assign_shards(self.shards, ids)):
            if index is None:
                self.unplaced.append(arxiv_id)
            else:
                self.wanted[self.shards[index]["path"]].add(arxiv_id)

    def run(self) -> None:
        try:
            self.loop()
        except Exception:
            self.logger.exception("stopped")
            log.error("sources stopped; see sources.log")

    def loop(self) -> None:
        outcomes = read_outcomes()
        todo = [shard for shard in self.shards
                if any(outcomes.get(i, {}).get("status") not in FINAL for i in self.wanted[shard["path"]])]
        self.logger.info("%d of %d shards to fetch (%.0f GB)", len(todo), len(self.shards),
                         sum(shard["size"] for shard in todo) / 1e9)
        with SOURCES.open("a", encoding="utf-8") as log_file:
            for arxiv_id in self.unplaced:
                if arxiv_id not in outcomes:
                    write_outcome(log_file, arxiv_id, "missing")
        fetched: queue.Queue = queue.Queue(maxsize=1)
        waiting: queue.Queue = queue.Queue()
        for shard in todo:
            waiting.put(shard)
        for _ in range(FETCHERS):
            threading.Thread(target=self.fetch_all, args=(waiting, fetched), daemon=True,
                             name="fetch").start()
        unpacking: dict[multiprocessing.process.BaseProcess, str] = {}
        fetching = FETCHERS
        while not stop.is_set() and (fetching or unpacking):
            for process in [process for process in unpacking if not process.is_alive()]:
                shard_path = unpacking.pop(process)
                process.join()
                if process.exitcode:
                    raise RuntimeError(f"{shard_path}: unpack exit {process.exitcode}")
            if fetching and len(unpacking) < UNPACKERS:
                try:
                    item = fetched.get(timeout=5)
                except queue.Empty:
                    continue
                if item is None:
                    fetching -= 1
                    continue
                shard, path = item
                wanted = {i for i in self.wanted[shard["path"]] if outcomes.get(i, {}).get("status") not in FINAL}
                process = multiprocessing.get_context("spawn").Process(
                    target=ShardUnpacker(shard, path, wanted).run, name="unpack")
                process.start()
                unpacking[process] = shard["path"]
            else:
                multiprocessing.connection.wait([process.sentinel for process in unpacking], timeout=5)
        for process in unpacking:
            process.join()  # killed by the SIGTERM sent to the process group
        if not stop.is_set():
            self.logger.info("all sources prepared")

    def fetch_all(self, waiting: queue.Queue, fetched: queue.Queue) -> None:
        while True:
            try:
                shard = waiting.get_nowait()
            except queue.Empty:
                break
            path = SHARD_DIR / shard["path"]
            partial = path.with_name(path.name + ".part")
            path.parent.mkdir(parents=True, exist_ok=True)
            url = hf_hub_url(DATASET, shard["path"], repo_type="dataset", revision=self.revision)
            started = time.monotonic()
            while not path.exists() and not stop.is_set():
                # -C - resumes the partial file of an earlier attempt.
                # --speed-limit/--speed-time end a slow connection; the next one can get a faster server.
                result = subprocess.run(["curl", "-fsSL", "-C", "-", "--limit-rate", self.rate,
                                         "--speed-limit", "10000000", "--speed-time", "120",
                                         "-o", str(partial), url], capture_output=True, text=True)
                if result.returncode:  # network trouble: retry the same shard
                    self.logger.warning("%s: curl exit %d %s; retrying in %d s", shard["path"],
                                        result.returncode, result.stderr.strip(), RETRY_PAUSE)
                    stop.wait(RETRY_PAUSE)
                else:
                    partial.rename(path)
            if stop.is_set():
                return
            self.logger.info("%s fetched: %.1f GB in %.0f s", shard["path"], shard["size"] / 1e9,
                             time.monotonic() - started)
            fetched.put((shard, path))
        fetched.put(None)


class ShardUnpacker:
    """Spawned child process: writes one shard's wanted papers to eprints/
    and their outcomes to sources.jsonl, then deletes the shard. A stop kills
    it; its unpacked papers are logged, the rest wait for the next start."""

    def __init__(self, shard: dict, path: pathlib.Path, wanted: set[str]):
        self.shard = shard
        self.path = path
        self.wanted = wanted

    def run(self) -> None:
        setup_logging([], foreground=False)
        logger = logging.getLogger("sources")
        started = time.monotonic()
        try:
            with SOURCES.open("a", encoding="utf-8") as log_file:
                counts = self.unpack(log_file)
        except Exception:
            logger.exception("%s: unpack failed", self.shard["path"])
            raise
        self.path.unlink()
        logger.info("%s: %s in %.0f s", self.shard["path"], dict(counts), time.monotonic() - started)

    def unpack(self, log_file) -> collections.Counter:
        wanted = set(self.wanted)
        counts: collections.Counter = collections.Counter()
        parquet = pq.ParquetFile(self.path)
        current: str | None = None
        files: list[tuple[str, bytes]] = []

        def finish() -> None:
            if current is None:
                return
            status = "ok" if any(p.lower().endswith(TEX_SUFFIXES) for p, _ in files) else "no_tex"
            write_eprint(current, files)
            write_outcome(log_file, current, status, files=len(files), bytes=sum(len(c) for _, c in files),
                          shard=self.shard["path"])
            wanted.discard(current)
            counts[status] += 1

        selection = pc.field("paper_id").isin(list(wanted))
        for group in range(parquet.num_row_groups):
            if not wanted:  # the current paper stays wanted until finished
                break
            table = parquet.read_row_group(group, columns=["paper_id", "path", "content"])
            table = table.filter(selection)
            for paper_id, file_path, content in zip(*(table.column(c).to_pylist()
                                                      for c in ("paper_id", "path", "content"))):
                if paper_id != current:
                    finish()
                    current, files = paper_id, []
                files.append((file_path, content))
        finish()
        for arxiv_id in sorted(wanted):
            write_outcome(log_file, arxiv_id, "missing", shard=self.shard["path"])
            counts["missing"] += 1
        return counts


# ─────────── Claims on the download host ───────────

# Shell snippets, run locally on the download host or there over ssh, so
# claims are atomic (mkdir) across machines. Arguments: data dir, pipeline, ...
CLAIM = r'''
dir="$1/claims/$2"; host=$3; end=$4
mkdir -p "$dir"
for ((b = 0; b < end; b++)); do
    name=$(printf %05d "$b")
    [ -d "$dir/$name" ] && continue
    if mkdir "$dir/$name" 2>/dev/null; then echo "$host" > "$dir/$name/host"; echo "$b"; exit 0; fi
done
exit 0
'''
MINE = r'''
dir="$1/claims/$2"; host=$3
for d in "$dir"/*/; do
    [ -d "$d" ] && [ ! -e "$d/done" ] && [ "$(cat "$d/host" 2>/dev/null)" = "$host" ] && basename "$d"
done
exit 0
'''
DONE = r'''echo "$4" > "$1/claims/$2/$3/done"'''
PAGES = r'''
for dir in "$1"/claims/*/; do
    [ -d "$dir" ] || continue
    echo "$(basename "$dir") $(cat "$dir"*/done 2>/dev/null | awk '{ s += $1 } END { print s + 0 }')"
done
exit 0
'''
RELEASE = r'''
host=$2
for d in "$1"/claims/*/*/; do
    [ -d "$d" ] && [ ! -e "$d/done" ] && [ "$(cat "$d/host" 2>/dev/null)" = "$host" ] && rm -r "$d" && echo "${d%/}"
done
exit 0
'''


class Coordinator:
    """Claims and shared state on the download host; `host` None means this
    machine is the download host."""

    def __init__(self, host: str | None):
        self.host = host
        self.me = socket.gethostname()
        home = pathlib.Path.home()
        self.remote_data = str(DATA.relative_to(home)) if DATA.is_relative_to(home) else str(DATA)
        self.sync_lock = threading.Lock()
        self.synced_at = 0.0
        self.pages_lock = threading.Lock()
        self.pages: dict[str, int] = {}
        self.pages_at = 0.0
        self.eprint_lock = threading.Lock()
        self.eprint_users: collections.Counter = collections.Counter()  # local e-print -> open blocks
        self.connections = threading.BoundedSemaphore(CONNECTIONS)

    def run(self, command: list[str], text: str = "") -> str:
        """Runs a command that reaches the download host, again after each failure."""
        if command[0] == "rsync":
            command = [command[0], "-e", " ".join(SSH), *command[1:]]
        while True:
            with self.connections:
                result = subprocess.run(command, input=text, capture_output=True, text=True)
            if not result.returncode:
                return result.stdout
            if stop.is_set():
                raise subprocess.CalledProcessError(result.returncode, command, result.stdout,
                                                    result.stderr)
            log.warning("%s exit %d %s; retrying in %d s", command[0], result.returncode,
                        result.stderr.strip()[-300:], RETRY_PAUSE)
            stop.wait(RETRY_PAUSE)

    def shell(self, script: str, *args: str) -> str:
        data = self.remote_data if self.host else str(DATA)
        command = ["bash", "-s", "--", data, *args]
        if self.host:
            command = [*SSH, self.host, *command]
        return self.run(command, script)

    def claim(self, pipeline: str, ready_blocks: int) -> int | None:
        out = self.shell(CLAIM, pipeline, self.me, str(ready_blocks)).strip()
        return int(out) if out else None

    def my_open_blocks(self, pipeline: str) -> list[int]:
        return sorted(int(name) for name in self.shell(MINE, pipeline, self.me).split())

    def mark_done(self, pipeline: str, block: int, pages: int) -> None:
        self.shell(DONE, pipeline, f"{block:05d}", str(pages))

    def done_pages(self) -> dict[str, int]:
        """Pages of each pipeline's done blocks, on all machines."""
        with self.pages_lock:
            if time.monotonic() - self.pages_at >= STATE_AGE:
                self.pages = {name: int(pages) for name, pages in
                              (line.split() for line in self.shell(PAGES).splitlines())}
                self.pages_at = time.monotonic()
            return self.pages

    def sync_state(self) -> None:
        """Workers: copy the stream and the source outcomes (at most once a minute)."""
        if not self.host:
            return
        with self.sync_lock:
            if time.monotonic() - self.synced_at < STATE_AGE:
                return
            DATA.mkdir(parents=True, exist_ok=True)
            remote = f"{self.host}:{self.remote_data}"
            self.run(["rsync", "-a", f"{remote}/stream.jsonl", f"{remote}/sources.jsonl", f"{DATA}/"])
            self.synced_at = time.monotonic()

    def fetch_sources(self, arxiv_ids: list[str]) -> None:
        """Workers: copy a block's e-prints from the download host."""
        if not self.host or not arxiv_ids:
            return
        with self.eprint_lock:
            self.eprint_users.update(arxiv_ids)
        EPRINTS.mkdir(parents=True, exist_ok=True)
        names = "".join(f"{arxiv_id}.tar.gz\n" for arxiv_id in arxiv_ids)
        self.run(["rsync", "-a", "--files-from=-", f"{self.host}:{self.remote_data}/eprints/",
                  f"{EPRINTS}/"], names)

    def push_results(self, pipeline: str, arxiv_ids: list[str]) -> None:
        """Workers: copy a finished block's outputs to the download host."""
        if not self.host:
            return
        paths = [f"papers/{arxiv_id}/{entry.name}\n" for arxiv_id in arxiv_ids
                 if (PAPERS / arxiv_id).is_dir()
                 for entry in (PAPERS / arxiv_id).iterdir() if entry.name.startswith(f"{pipeline}.")]
        self.run(["rsync", "-a", "-r", "--files-from=-", f"{DATA}/", f"{self.host}:{self.remote_data}/"],
                 "".join(paths))

    def drop_local(self, pipeline: str, arxiv_ids: list[str]) -> None:
        """Workers: delete a pushed block's outputs, and its e-prints once no
        open block on this machine uses them."""
        if not self.host:
            return
        for arxiv_id in arxiv_ids:
            if not (PAPERS / arxiv_id).is_dir():
                continue
            for entry in (PAPERS / arxiv_id).iterdir():
                if entry.name.startswith(f"{pipeline}."):
                    shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
        with self.eprint_lock:
            self.eprint_users.subtract(arxiv_ids)
            for arxiv_id in arxiv_ids:
                if self.eprint_users[arxiv_id] <= 0:
                    del self.eprint_users[arxiv_id]
                    (EPRINTS / f"{arxiv_id}.tar.gz").unlink(missing_ok=True)


# ─────────── Pipelines ───────────

def report_path(arxiv_id: str, pipeline: str) -> pathlib.Path:
    return PAPERS / arxiv_id / f"{pipeline}.report.json"


def read_report(arxiv_id: str, pipeline: str) -> dict | None:
    try:
        return json.loads(report_path(arxiv_id, pipeline).read_text())
    except FileNotFoundError:
        return None


def succeeded(report: dict) -> bool:
    return report["status"] in ("ok", "succeeded")  # GroundTeX: succeeded


def report_pages(report: dict) -> int:
    if report["status"] == "succeeded":
        return report["output"]["n_pages"]
    return report.get("pages", 0)


def write_report(arxiv_id: str, pipeline: str, report: dict) -> None:
    path = report_path(arxiv_id, pipeline)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(report, ensure_ascii=False) + "\n")
    part.replace(path)


def convert_groundtex(arxiv_id: str) -> None:
    """One paper in a container of its own, which writes the paper's report
    and keeps the e-print. A container that ends without a report gets a
    worker_crash report, so the paper counts as failed; docker's own errors
    (125 to 127: no daemon, no image) and a stop leave none."""
    directory = PAPERS / arxiv_id
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (directory / "groundtex.worker.log").open("w") as worker_log:
        returncode = subprocess.run(
            ["docker", "run", "--rm", "--init", "--user", f"{os.getuid()}:{os.getgid()}",
             "-v", f"{DATA}:/data", "groundtex:dataset",
             "python", "-X", "faulthandler", "-m", "groundtex", "run", arxiv_id, "--offline",
             "--out-root", "/data/papers", "--eprint-cache", "/data/eprints",
             "--compile-timeout", str(COMPILE_TIMEOUT), "--remove-build-files"],
            stdout=worker_log, stderr=subprocess.STDOUT).returncode
    if report_path(arxiv_id, "groundtex").exists() or stop.is_set() or returncode in (125, 126, 127):
        return
    for name in DELIVERABLES:
        (directory / name).unlink(missing_ok=True)
    crash = RunReport(arxiv_id, elapsed_seconds=round(time.monotonic() - started, 3),
                      outcome=Crashed(FailureReason.WORKER_CRASH,
                                      f"container ended without a report (exit code {returncode}); "
                                      "see groundtex.worker.log"))
    write_report(arxiv_id, "groundtex", crash.as_dict())


# Pipelines that run over the stream: converter and docker images per name.
# A converter takes an arXiv id and leaves papers/<id>/<pipeline>.report.json
# with a status ("ok" or "succeeded" for success) and the page count
# ("pages", or GroundTeX's output.n_pages).
CONVERTERS: dict[str, Callable[[str], None]] = {"groundtex": convert_groundtex}
IMAGES = {"groundtex": ["groundtex:dataset"]}


class JobPool:
    """This machine's job slots, shared by its pipelines. A free slot goes to
    the waiting pipeline with the fewest pages in done blocks; while
    finishing, to any waiting pipeline. A pipeline waits from `enter`
    until `withdraw`: from its start and while it opens a block, until no
    block is ready for it."""

    def __init__(self, jobs: int, coordinator: Coordinator):
        self.jobs = jobs
        self.free = jobs
        self.coordinator = coordinator
        self.waiting: set[str] = set()
        self.changed = threading.Condition()

    def enter(self, pipeline: str) -> None:
        """Count the pipeline as waiting for slots."""
        with self.changed:
            self.waiting.add(pipeline)

    def acquire(self, pipeline: str, interrupted: Callable[[], bool]) -> bool:
        """Take a slot; False once `interrupted()` is true or on stop."""
        while not stop.is_set():
            pages = self.coordinator.done_pages()
            with self.changed:
                if interrupted():
                    return False
                lowest = min(self.waiting, key=lambda name: (pages.get(name, 0), name))
                if self.free and (finishing.is_set() or pipeline == lowest):
                    self.free -= 1
                    return True
                self.changed.wait(5)
        return False

    def release(self) -> None:
        with self.changed:
            self.free += 1
            self.changed.notify_all()

    def withdraw(self, pipeline: str) -> None:
        with self.changed:
            self.waiting.discard(pipeline)
            self.changed.notify_all()


class PipelineWorker:
    """Claims blocks for one pipeline and converts their papers in slots of
    the machine's job pool."""

    def __init__(self, pipeline: str, pool: JobPool, rows: list[dict], coordinator: Coordinator):
        self.pipeline = pipeline
        self.pool = pool
        self.rows = rows
        self.coordinator = coordinator
        self.logger = logging.getLogger(pipeline)
        self.queue: collections.deque[tuple[int, str]] = collections.deque()
        self.open: dict[int, list[str]] = {}       # block -> its convertible papers
        self.outstanding: collections.Counter = collections.Counter()  # block -> unfinished papers
        self.resume = coordinator.my_open_blocks(pipeline)
        self.closing: list[threading.Thread] = []
        self.missing_reports = 0

    def block_ids(self, block: int) -> list[str]:
        """Papers of a block that have a source (PDF-only and missing papers do not)."""
        outcomes = read_outcomes()
        return [row["arxiv_id"] for row in self.rows[block * BLOCK_SIZE:(block + 1) * BLOCK_SIZE]
                if outcomes.get(row["arxiv_id"], {}).get("status") == "ok"]

    def ready_blocks(self) -> int:
        """Number of leading blocks whose downloads are all final."""
        prefix = complete_prefix(self.rows, read_outcomes())
        return len(self.rows) // BLOCK_SIZE + 1 if prefix == len(self.rows) else prefix // BLOCK_SIZE

    def next_block(self) -> int | None:
        """A block this machine claimed earlier, else a new one (none while
        finishing); only fully downloaded blocks."""
        self.coordinator.sync_state()
        ready = self.ready_blocks()
        for block in self.resume:
            if block < ready:
                self.resume.remove(block)
                return block
        return None if finishing.is_set() else self.coordinator.claim(self.pipeline, ready)

    def open_block(self, block: int) -> None:
        ids = self.block_ids(block)
        self.coordinator.fetch_sources(ids)
        todo = [arxiv_id for arxiv_id in ids if not report_path(arxiv_id, self.pipeline).exists()]
        self.open[block] = ids
        self.outstanding[block] = len(todo)
        self.queue.extend((block, arxiv_id) for arxiv_id in todo)
        self.logger.info("block %d: %d papers, %d to convert", block, len(ids), len(todo))
        if not todo:
            self.finish_block(block)

    def finish_block(self, block: int) -> None:
        ids = self.open.pop(block)
        del self.outstanding[block]
        thread = threading.Thread(target=self.close_block, args=(block, ids),
                                  name=f"{self.pipeline}-{block}")
        self.closing.append(thread)
        thread.start()

    def close_block(self, block: int, ids: list[str]) -> None:
        """Push a finished block's results, mark it done, drop local copies."""
        reports = [read_report(arxiv_id, self.pipeline) for arxiv_id in ids]
        ok = [r for r in reports if r and succeeded(r)]
        pages = sum(report_pages(r) for r in ok)
        try:
            self.coordinator.push_results(self.pipeline, ids)
            self.coordinator.mark_done(self.pipeline, block, pages)
        except subprocess.CalledProcessError as error:
            # The block stays claimed and runs again at the next start.
            self.logger.warning("block %d: %s failed: %s", block, error.cmd[0], error.stderr.strip())
            return
        self.logger.info("block %d done: %d of %d ok, %d pages", block, len(ok), len(ids), pages)
        self.coordinator.drop_local(self.pipeline, ids)

    def record(self, block: int, arxiv_id: str) -> None:
        report = read_report(arxiv_id, self.pipeline)
        if report is None:
            if stop.is_set():
                return
            # Not a paper failure (docker or GroundTeX itself); keep the block open.
            self.missing_reports += 1
            self.logger.error("%s: no report written", arxiv_id)
            if self.missing_reports >= 5:
                raise RuntimeError(f"{self.pipeline}: 5 papers in a row without a report")
            return
        self.missing_reports = 0
        detail = (f"{report_pages(report)} pages" if succeeded(report)
                  else report.get("failure", {}).get("reason") or report.get("error", "")[:200])
        self.logger.info("%s %s %s", arxiv_id, report["status"], detail)
        self.outstanding[block] -= 1
        if self.outstanding[block] == 0:
            self.finish_block(block)

    def run(self) -> None:
        try:
            self.loop()
        except Exception:
            if stop.is_set():  # e.g. a connection to the download host ended by `stop`
                self.logger.info("stopped")
                return
            self.logger.exception("stopped")
            log.error("%s stopped; see %s.log", self.pipeline, self.pipeline)

    def loop(self) -> None:
        active: dict[Future, tuple[int, str]] = {}
        try:
            with ThreadPoolExecutor(max_workers=self.pool.jobs) as executor:
                self.pool.enter(self.pipeline)
                while not stop.is_set():
                    for future in [future for future in active if future.done()]:
                        block, arxiv_id = active.pop(future)
                        future.result()
                        self.record(block, arxiv_id)
                    if self.queue:
                        if self.pool.acquire(self.pipeline, lambda: any(f.done() for f in active)):
                            block, arxiv_id = self.queue.popleft()
                            future = executor.submit(CONVERTERS[self.pipeline], arxiv_id)
                            future.add_done_callback(lambda _: self.pool.release())
                            active[future] = (block, arxiv_id)
                        continue
                    claimed = self.next_block()
                    if claimed is not None:
                        self.pool.enter(self.pipeline)
                        self.open_block(claimed)
                        continue
                    self.pool.withdraw(self.pipeline)
                    if finishing.is_set() and not active and not self.open and not self.resume:
                        self.logger.info("open blocks finished")
                        break
                    elif active:
                        wait(active, timeout=IDLE_PAUSE, return_when=FIRST_COMPLETED)
                    else:
                        stop.wait(IDLE_PAUSE)  # every ready block is claimed: wait for downloads
                wait(active)
        finally:
            self.pool.withdraw(self.pipeline)
            for thread in self.closing:
                thread.join()


# ─────────── run / start / stop ───────────

def program_name() -> str:
    return " ".join([pathlib.Path(PROGRAM[0]).name, *PROGRAM[1:]])


def running_pid() -> int | None:
    """Pid of this machine's `run`, if one is alive."""
    try:
        pid = int(PID_FILE.read_text().split()[0])
        cmdline = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, ValueError, IndexError):
        return None
    # The arguments of a process are separated by NUL bytes.
    return pid if f"{program_name()} run".replace(" ", "\0").encode() in cmdline else None


def setup_logging(pipelines: list[str], foreground: bool) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s",
                                  "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # run.log: lifecycle messages plus every warning and error.
    run_handler = logging.FileHandler(LOGS / "run.log")
    run_handler.addFilter(lambda record: record.name == "run" or record.levelno >= logging.WARNING)
    handlers: list[logging.Handler] = [run_handler]
    if foreground:
        handlers.append(logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    for name in ["sources", *pipelines]:
        handler = logging.FileHandler(LOGS / f"{name}.log")
        handler.setFormatter(formatter)
        logging.getLogger(name).addHandler(handler)


def shutdown(signum, frame) -> None:
    """Stop feeding work and end the running containers; their papers get no
    result and run again next time."""
    log.info("received %s, stopping", signal.Signals(signum).name)
    stop.set()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.killpg(os.getpgid(0), signal.SIGTERM)  # docker clients pass it to their containers


def finish(signum, frame) -> None:
    log.info("received %s, finishing the open blocks", signal.Signals(signum).name)
    finishing.set()


def run(args: argparse.Namespace) -> int:
    if (pid := running_pid()) and pid != os.getpid():
        sys.exit(f"already running (pid {pid}); `{program_name()} stop` first")
    me = socket.gethostname()
    if args.host:
        if args.host == me:
            sys.exit("--host names this machine; the download host runs without --host")
    else:
        recorded = DOWNLOAD_HOST.read_text().strip() if DOWNLOAD_HOST.exists() else me
        if recorded != me:
            sys.exit(f"{DOWNLOAD_HOST} names {recorded}: run workers with --host {recorded}")
    pipelines = args.pipelines or list(CONVERTERS)
    for pipeline in pipelines:
        for image in IMAGES[pipeline]:
            if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
                sys.exit(f"docker image {image} missing")
    setup_logging(pipelines, foreground=args.foreground_log)
    for directory in (EPRINTS, PAPERS, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{os.getpid()} {me}\n")
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGUSR1, finish)
    try:
        supervise(args, pipelines)
    finally:
        PID_FILE.unlink(missing_ok=True)
    return 0


def supervise(args: argparse.Namespace, pipelines: list[str]) -> None:
    me = socket.gethostname()
    coordinator = Coordinator(args.host)
    coordinator.sync_state()
    rows = read_stream()
    threads = []
    if not args.host:
        DOWNLOAD_HOST.write_text(me + "\n")
    if not args.host and not args.no_sources:
        # Daemon: a shard download in progress must not delay `stop`; it resumes next time.
        threading.Thread(target=SourceFetcher(rows, args.download_rate).run, name="sources",
                         daemon=True).start()
    pool = JobPool(args.jobs, coordinator)
    for pipeline in pipelines:
        worker = PipelineWorker(pipeline, pool, rows, coordinator)
        threads.append(threading.Thread(target=worker.run, name=pipeline))
    log.info("started on %s (%s): %s, %d jobs", me,
             f"worker of {args.host}" if args.host else "download host", " ".join(pipelines), args.jobs)
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        for thread in threads:
            thread.join(timeout=1)
    log.info("stopped")


def start(args: argparse.Namespace, argv: list[str]) -> int:
    if pid := running_pid():
        print(f"already running (pid {pid})")
        return 0
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "run.out").open("a") as out:
        process = subprocess.Popen([sys.executable, *PROGRAM, "run", *argv],
                                   stdout=out, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(5)
    if process.poll() is not None:
        print(f"run exited at start; see {LOGS / 'run.out'}")
        return 1
    print(f"started (pid {process.pid}); logs in {LOGS}")
    return 0


def stop_command(args: argparse.Namespace) -> int:
    pid = running_pid()
    if not pid:
        print("not running")
        return 0
    if args.finish:
        os.kill(pid, signal.SIGUSR1)
        print("finishing the open blocks, then stopping; `stop` without --finish stops now")
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(120):
        if not pathlib.Path(f"/proc/{pid}").exists():
            print("stopped")
            return 0
        time.sleep(1)
    print(f"pid {pid} still running after 2 minutes")
    return 1


# ─────────── status / select / release ───────────

def scan(rows: list[dict], outcomes: dict[str, dict]) -> dict[str, dict]:
    """Per pipeline: claimed and done blocks, paper outcomes, pages, last-hour count."""
    hour_ago = time.time() - 3600
    stats = {}
    for pipeline in CONVERTERS:
        blocks = sorted(CLAIMS.glob(f"{pipeline}/*")) if (CLAIMS / pipeline).is_dir() else []
        done = [b for b in blocks if (b / "done").exists()]
        hosts = collections.Counter((b / "host").read_text().strip()
                                    for b in blocks if not (b / "done").exists() and (b / "host").exists())
        counts: collections.Counter = collections.Counter()
        pages = recent = 0
        for block in blocks:
            start_pos = int(block.name) * BLOCK_SIZE
            for row in rows[start_pos:start_pos + BLOCK_SIZE]:
                if outcomes.get(row["arxiv_id"], {}).get("status") != "ok":
                    continue
                path = report_path(row["arxiv_id"], pipeline)
                try:
                    report = json.loads(path.read_text())
                except FileNotFoundError:
                    counts["pending"] += 1
                    continue
                recent += path.stat().st_mtime > hour_ago
                counts["ok" if succeeded(report) else "fail"] += 1
                pages += report_pages(report) if succeeded(report) else 0
        stats[pipeline] = {"blocks": len(blocks), "done": len(done), "hosts": hosts,
                           "counts": counts, "pages": pages, "recent": recent}
    return stats


def status(args: argparse.Namespace) -> None:
    rows = read_stream()
    outcomes = read_outcomes()
    final = [o for o in outcomes.values() if o["status"] in FINAL]
    prefix = complete_prefix(rows, outcomes)
    pid = running_pid()
    state = f"running (pid {pid})" if pid else "not running"
    print(f"this machine: {state}; "
          f"download host: {DOWNLOAD_HOST.read_text().strip() if DOWNLOAD_HOST.exists() else '-'}")
    line = (f"sources: {len(final)} of {len(rows)} papers, complete up to position {prefix} "
            f"(block {prefix // BLOCK_SIZE})")
    if SHARDS.exists():
        shards = json.loads(SHARDS.read_text())
        open_shards = {shards[i]["path"] for row, i in zip(rows, assign_shards(shards, [r["arxiv_id"] for r in rows]))
                       if i is not None and outcomes.get(row["arxiv_id"], {}).get("status") not in FINAL}
        remaining = sum(shard["size"] for shard in shards if shard["path"] in open_shards)
        line += f"; shards {len(shards) - len(open_shards)} of {len(shards)} done, {remaining / 1e9:.0f} GB to go"
    hour_ago = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=1)).isoformat()
    recent = sum(o["at"] > hour_ago for o in final)
    if recent and len(final) < len(rows):
        line += (f"; {recent} papers in the last hour, remaining "
                 f"~{datetime.timedelta(hours=round((len(rows) - len(final)) / recent, 1))}")
    print(line)
    print(f"\n{'pipeline':10} {'blocks':>13} {'ok':>7} {'fail':>7} {'pending':>8} "
          f"{'pages':>8} {'last h':>7}  in progress")
    for pipeline, s in scan(rows, outcomes).items():
        c = s["counts"]
        hosts = ", ".join(f"{host} {n}" for host, n in sorted(s["hosts"].items())) or "-"
        print(f"{pipeline:10} {s['done']:6d} done/{s['blocks'] - s['done']:<2d} "
              f"{c['ok']:7d} {c['fail']:7d} {c['pending']:8d} {s['pages']:8d} {s['recent']:7d}  {hosts}")


def export(args: argparse.Namespace) -> None:
    """The stream's successful GroundTeX papers as WebDataset archives of
    PAPERS_PER_ARCHIVE papers, in arXiv id order, with per-paper attribution."""
    if args.output.exists():
        sys.exit(f"{args.output} exists")
    outcomes = read_outcomes()
    counts: collections.Counter = collections.Counter()
    samples = []
    for row in read_stream():
        arxiv_id = row["arxiv_id"]
        if outcomes.get(arxiv_id, {}).get("status") != "ok":
            counts["no_source"] += 1
            continue
        report = read_report(arxiv_id, "groundtex")
        if report is None:
            sys.exit(f"{arxiv_id}: not converted yet")
        if succeeded(report):
            samples.append(row)
        else:
            counts[report["status"]] += 1
    samples.sort(key=lambda row: row["arxiv_id"])  # ids start with YYMM: oldest first
    counts["exported"] = len(samples)
    staging = args.output.with_name(args.output.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    with (staging / "metadata.jsonl").open("w", encoding="utf-8") as metadata:
        for start_index in range(0, len(samples), PAPERS_PER_ARCHIVE):
            name = f"papers-{start_index // PAPERS_PER_ARCHIVE:05d}.tar"
            with tarfile.open(staging / name, "w") as archive:
                for row in samples[start_index:start_index + PAPERS_PER_ARCHIVE]:
                    arxiv_id = row["arxiv_id"]
                    line = json.dumps({**row, "archive": name,
                                       "source_url": f"https://arxiv.org/abs/{arxiv_id}",
                                       "modifications": "Recompiled with LuaLaTeX tagging; "
                                                        "annotations automatically extracted."},
                                      ensure_ascii=False)
                    metadata.write(line + "\n")
                    # The shared prefix makes PDF, annotations and metadata one WebDataset sample.
                    members = {name: (PAPERS / arxiv_id / name).read_bytes() for name in DELIVERABLES}
                    members["groundtex.metadata.json"] = line.encode("utf-8")
                    for filename, payload in members.items():
                        info = tarfile.TarInfo(f"{arxiv_id}/{filename}")  # no owner, group or mtime
                        info.size = len(payload)
                        archive.addfile(info, io.BytesIO(payload))
    (staging / "summary.json").write_text(json.dumps(dict(counts), indent=2) + "\n")
    staging.rename(args.output)
    print(json.dumps(dict(counts), indent=2))


def release(args: argparse.Namespace) -> None:
    """Free the unfinished blocks of a machine that left; others take them up."""
    if not DOWNLOAD_HOST.exists() or DOWNLOAD_HOST.read_text().strip() != socket.gethostname():
        sys.exit("run `release` on the download host")
    released = Coordinator(None).shell(RELEASE, args.host).split()
    print(f"released {len(released)} blocks" + "".join(f"\n  {path}" for path in released))


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    PROGRAM[1:] = sys.argv[1:len(sys.argv) - len(argv)]
    parser = argparse.ArgumentParser(prog=program_name(), description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help=f"build the stream from {DATASET}")
    p.add_argument("--revision", help="dataset commit (default: the current one, recorded in the summary)")
    p.add_argument("--months", nargs="+", required=True, type=month_range, metavar="FIRST-LAST",
                   help="month ranges YYMM-YYMM in stream order, backwards or forwards "
                        "(e.g. 2511-2403 2601-2607)")
    p.add_argument("--force", action="store_true", help="replan although downloads started")
    for name, text in (("run", "download (download host) and convert, in the foreground"),
                       ("start", "the same in the background")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--host", help="download host; omit on the download host itself")
        p.add_argument("--pipelines", nargs="+", choices=list(CONVERTERS), help="default: all")
        p.add_argument("--jobs", type=int, default=os.cpu_count(),
                       help="papers converted at the same time (default: number of CPUs)")
        p.add_argument("--no-sources", action="store_true",
                       help="download host: convert only, fetch no shards")
        p.add_argument("--download-rate", default="8M", type=byte_rate,
                       help="download host: shard download limit in bytes/s, curl syntax (default 8M), "
                            "shared by the downloads")
        p.add_argument("--foreground-log", action=argparse.BooleanOptionalAction,
                       default=name == "run", help=argparse.SUPPRESS)
    p = sub.add_parser("stop", help="stop this machine's run; running papers are redone later")
    p.add_argument("--finish", action="store_true",
                   help="claim no new blocks, stop once the open ones are done")
    sub.add_parser("status", help="download and conversion progress")
    p = sub.add_parser("release", help="free the unfinished blocks of a machine that left")
    p.add_argument("host")
    p = sub.add_parser("export", help="package the successful GroundTeX papers as WebDataset archives")
    p.add_argument("--output", type=pathlib.Path, required=True, help="new directory for the archives")
    args, rest = parser.parse_known_args(argv)
    if args.command == "start":
        return start(args, [*argv[1:], "--no-foreground-log"])
    if rest:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    return {"plan": plan, "run": run, "stop": stop_command, "status": status,
            "release": release, "export": export}[args.command](args) or 0
