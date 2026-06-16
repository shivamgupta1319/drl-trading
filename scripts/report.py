#!/usr/bin/env python3
"""
CLI script to generate performance reports.

Usage:
    python scripts/report.py
    python scripts/report.py --session 20260616_091500
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analytics.reporter import generate_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("report")


def main():
    parser = argparse.ArgumentParser(description="Generate performance report")
    parser.add_argument("--session", default=None, help="Trading session ID")
    parser.add_argument("--output", default=None, help="Output file path")
    args = parser.parse_args()

    logger.info("Generating performance report...")
    content = generate_report(
        session=args.session,
        output_path=args.output,
    )
    print(content)


if __name__ == "__main__":
    main()
