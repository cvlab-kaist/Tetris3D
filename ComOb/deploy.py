#!/usr/bin/env python3
"""Portable entry point; generation and rendering use separate Python processes."""
from deployment.cli import main
import signal

def interrupted(signum, frame):
    raise KeyboardInterrupt

if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())
