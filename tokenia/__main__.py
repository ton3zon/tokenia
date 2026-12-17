"""``python3 -m tokenia``: the same as the ``tokenia`` command (``tokenia --help``)."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
