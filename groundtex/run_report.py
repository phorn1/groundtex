"""Run-report data model shared by the pipeline stages: the stage/status
vocabulary, the failure exceptions stages raise, the outcome union and the
RunReport record serialized to report.json.
"""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path


class Stage(StrEnum):
    """Pipeline stages, in execution order — a failure report names the stage
    the run stopped at."""
    DOWNLOAD = "download"
    PREPARE = "prepare"     # unpack e-print, find toplevel .tex, inject DocumentMetadata
    PATCH_SOURCES = "patch_sources"   # table texsource + tikz Figure wraps
    COMPILE = "compile"
    EXTRACT_GT = "extract_gt"


class RunStatus(StrEnum):
    """Terminal outcome of the run."""
    SUCCEEDED = "succeeded"
    ABORTED = "aborted"
    FAILED = "failed"


class FailureReason(StrEnum):
    DOWNLOAD_FAILED = "download_failed"
    WRAPPER_UNSUPPORTED = "wrapper_unsupported"
    LONGTABLE_UNSUPPORTED = "longtable_unsupported"
    TABLE_ENV_UNSUPPORTED = "table_env_unsupported"
    SOURCE_PARSE_FAILURE = "source_parse_failure"
    NO_DOCUMENTCLASS = "no_documentclass"
    NO_TOPLEVEL_TEX = "no_toplevel_tex"
    PDF_ONLY_SOURCE = "pdf_only_source"
    COMPILE_ERROR = "compile_error"
    COMPILE_TIMEOUT = "compile_timeout"
    HEADINGS_UNTAGGED = "headings_untagged"
    STRUCT_TREE_DISCONNECTED = "struct_tree_disconnected"
    HEADINGS_NESTED_IN_TEXT = "headings_nested_in_text"
    PDF_PAGES_INSERTED = "pdf_pages_inserted"
    TEXT_UNTAGGED = "text_untagged"
    SOURCE_MAPPING_COLLISION = "source_mapping_collision"
    FORMULA_PAGE_SPLIT = "formula_page_split"
    TABLE_TEXT_OUTSIDE_CELLS = "table_text_outside_cells"
    TABLE_GRID_IRREGULAR = "table_grid_irregular"
    TABLE_SOURCE_MISSING = "table_source_missing"
    WORKER_CRASH = "worker_crash"   # dataset worker process died without a report
    UNEXPECTED = "unexpected"


class Fault(StrEnum):
    PAPER = "paper"          # fails even at bare tagging — out of scope
    PIPELINE = "pipeline"    # bare tagging works, our wrapping broke it
    UNKNOWN = "unknown"      # control compile could not decide


class PipelineAbort(Exception):
    """A stage refused to proceed by design — an unsupported construct or
    malformed input, not an unexpected crash. Carries the Aborted outcome the
    run report records."""

    def __init__(self, reason: FailureReason, detail: str,
                 file: str | None = None, offset: int | None = None,
                 snippet: str | None = None):
        super().__init__(detail)
        self.outcome = Aborted(reason, detail, file, offset, snippet)


class CompileFailure(Exception):
    """The compile stage produced no usable PDF — latexmk made none, the log
    records a LaTeX error, the source's sectioning commands yielded no
    heading struct elements, headings are nested under paragraphs, or
    content-owning struct elements are unreachable from the structure tree
    root. Distinct from PipelineAbort:
    a FAILED run whose fault a control compile classifies, not a by-design
    ABORTED guard."""

    def __init__(self, reason: FailureReason, detail: str | None, log_path: Path):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail
        self.log_path = log_path
        self.fault = Fault.UNKNOWN


@dataclass
class Output:
    n_blocks: int
    n_pages: int
    label_counts: dict[str, int]
    # Author macros left standing after expansion, name -> count. A non-empty
    # tally marks fields a runaway (self-feeding) definition made expansion
    # revert to their original text.
    unexpanded_macros: dict[str, int] = field(default_factory=dict)


# ─────────── Run outcome (a discriminated union) ───────────
# Exactly one variant per run, each carrying only the fields valid for its
# status — the "which field on which status" invariant lives in these types,
# not in prose. `status` is fixed per variant (the union discriminant) and
# serializes with the rest under asdict.

@dataclass
class Succeeded:
    output: Output
    status: RunStatus = field(default=RunStatus.SUCCEEDED, init=False)


@dataclass
class Aborted:
    """A by-design guard fired (PipelineAbort). offset/snippet locate the
    offending construct when the guard supplies them."""
    reason: FailureReason
    detail: str
    file: str | None = None
    offset: int | None = None
    snippet: str | None = None
    status: RunStatus = field(default=RunStatus.ABORTED, init=False)


@dataclass
class CompileFailed:
    """No usable PDF, a logged LaTeX error, sectioning commands that yielded
    no heading struct elements, headings nested under paragraphs, or content
    disconnected from the structure tree root. A control compile
    classifies fault as paper (out of scope) or pipeline (our wrapping broke it);
    timeouts skip the control and retain unknown fault. detail carries the first
    LaTeX error from the log, when there is one."""
    reason: FailureReason
    fault: Fault
    detail: str | None
    status: RunStatus = field(default=RunStatus.FAILED, init=False)


@dataclass
class Crashed:
    """An unexpected exception, or a run that never reached a defined outcome."""
    reason: FailureReason
    detail: str
    status: RunStatus = field(default=RunStatus.FAILED, init=False)


Outcome = Succeeded | Aborted | CompileFailed | Crashed


@dataclass
class RunReport:
    """The full per-run record serialized to report.json. The outcome union
    holds the status-specific fields; `stage` tracks the stage currently
    running, so a failure report can name where the run stopped."""
    arxiv_id: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    main_tex: str | None = None
    stage: Stage | None = None
    elapsed_seconds: float | None = None
    outcome: Outcome = field(
        default_factory=lambda: Crashed(FailureReason.UNEXPECTED, "run did not complete"))

    def as_dict(self) -> dict:
        """The report.json shape: identity and run status up front, then the
        output summary on success, or a single `failure` object naming the
        stage the run stopped at plus the outcome's status-specific fields.
        None-valued fields are omitted."""
        doc: dict = {k: v for k, v in {
            "arxiv_id": self.arxiv_id,
            "timestamp": self.timestamp,
            "status": self.outcome.status,
            "main_tex": self.main_tex,
            "elapsed_seconds": self.elapsed_seconds,
        }.items() if v is not None}
        if isinstance(self.outcome, Succeeded):
            output = asdict(self.outcome.output)
            if not output["unexpanded_macros"]:
                del output["unexpanded_macros"]
            doc["output"] = output
        else:
            failure = {"stage": self.stage, **asdict(self.outcome)}
            del failure["status"]
            doc["failure"] = {k: v for k, v in failure.items() if v is not None}
        return doc
