"""Let a STORM-1 GPU finish its current training stage, then stop its queue worker."""

import argparse
import re
import subprocess
import sys

from queue_train import QUEUE_DIR, WorkerControl, detect_device, worker_key


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 1 and re.fullmatch(r"--[0-9]+", argv[0]):
        argv = [argv[0][2:]]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", metavar="GPU", help="physical GPU index, e.g. 3 or --3")
    args = parser.parse_args(argv)
    try:
        device = detect_device(args.gpu)
        WorkerControl(QUEUE_DIR, worker_key(device)).request_stop()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Stop request failed: {error}\n")
    print(f"GPU {args.gpu}: stop requested. The worker will exit after the current training stage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
