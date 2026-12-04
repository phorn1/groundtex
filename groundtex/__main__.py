"""The groundtex command.

    groundtex run        compile arXiv papers and extract their annotations
    groundtex extract    extract from a tagged PDF that is already compiled
    groundtex markdown   convert extractions to one Markdown file per page
    groundtex dataset    build the dataset from the arXiv stream

`groundtex <command> --help` lists a command's options.
"""

import importlib
import sys

# Each command's module is imported only when the command runs: `dataset`
# needs the packages of the `dataset` dependency group, the others do not.
COMMANDS = {
    "run": "arxiv_pipeline",
    "extract": "extract_ground_truth",
    "markdown": "convert_to_markdown",
    "dataset": "dataset_pipeline",
}


def main() -> int:
    if sys.argv[1:2] in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__, file=sys.stderr)
        return 2
    module = importlib.import_module(f"groundtex.{COMMANDS[sys.argv[1]]}")
    return module.main(sys.argv[2:]) or 0


if __name__ == "__main__":
    sys.exit(main())
