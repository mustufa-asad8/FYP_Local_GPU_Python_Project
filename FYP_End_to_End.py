"""Backward-compatible entry point for the packaged research CLI."""

import sys

from fyp_biometric import *
from fyp_biometric import main


if __name__ == '__main__' and 'ipykernel' not in sys.modules:
    main()
