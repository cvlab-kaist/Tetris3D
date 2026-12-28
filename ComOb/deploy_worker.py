#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'vendor/comob-v2/src'),str(ROOT/'vendor/comob-v3/src'),str(ROOT/'rendering')]

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    if args.stage=='interaction-pool':
        from deployment.interaction_pool import build
        build(config)
    elif args.stage in ('prepare-render','seal','verify'):
        from deployment.raw import prepare,seal,verify
        {'prepare-render':prepare,'seal':seal,'verify':verify}[args.stage](config)
    else:
        from deployment.tetris import training_view,inference_input
        {'training-view':training_view,'inference-input':inference_input}[args.stage](config)
