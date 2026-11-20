"""PokéScanner entry point — `py main.py [--demo | --select-roi | --slab-test | ...]`.

All logic lives in the `pokescanner` package; see pokescanner/cli.py.
"""
from pokescanner.cli import main

if __name__ == "__main__":
    main()
