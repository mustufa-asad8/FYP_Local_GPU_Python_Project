"""Primary project entry point for pipeline commands and the dashboard."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from fyp_biometric.cli import main as pipeline_main
from fyp_biometric.dashboard import main as dashboard_main


def main(argv: Sequence[str] | None = None) -> None:
    """Route dashboard requests separately and send every other command to the CLI."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == 'dashboard':
        dashboard_main(arguments[1:])
        return
    pipeline_main(arguments)


if __name__ == '__main__':
    main()
