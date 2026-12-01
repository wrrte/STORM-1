"""Preview or prune TITAN RTX warmups outside the confirmed combinations and GPU allocation."""

import argparse
from pathlib import Path
import sqlite3

from check_shared_warmup_results import TITAN
from prune_a6000_warmups import prune
from prune_3090_warmups import ALLOCATION
from queue_train import ROOT


COMPARISON = ROOT / "results/shared_warmup_selection_titan_rtx_check.xlsx"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=COMPARISON)
    parser.add_argument("--allocation", type=Path, default=ALLOCATION)
    parser.add_argument("--apply", action="store_true", help="Permanently apply the previewed cleanup")
    args = parser.parse_args(argv)
    try:
        prune(args.comparison, args.allocation, model=TITAN, require_all_confirmed=True,
              include_unassigned=True, apply=args.apply)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
