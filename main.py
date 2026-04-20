"""
AlgoTrader India - Production-Grade Algorithmic Trading System
Entry point: python main.py --broker zerodha --instrument NIFTY
"""

import asyncio
import argparse
import signal
import sys
import os
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

from core.config_loader import ConfigLoader
from core.logger import get_logger
from core.scheduler import TradingScheduler
from core.orchestrator import TradingOrchestrator

logger = get_logger("main")


def parse_args():
    parser = argparse.ArgumentParser(description="AlgoTrader India - NSE/BSE Algo Trading System")
    parser.add_argument(
        "--broker",
        choices=["zerodha", "angelone", "fyers", "upstox"],
        required=True,
        help="Broker to use for trading"
    )
    parser.add_argument(
        "--instrument",
        choices=["NIFTY", "BANKNIFTY", "FINNIFTY"],
        default="NIFTY",
        help="Underlying instrument to trade"
    )
    parser.add_argument(
        "--mode",
        choices=["live", "paper", "backtest"],
        default="live",
        help="Trading mode"
    )
    parser.add_argument(
        "--config",
        default="config/config.json",
        help="Path to config file"
    )
    parser.add_argument(
        "--no-schedule",
        action="store_true",
        help="Run immediately without market-hours schedule (for testing)"
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("AlgoTrader India - Starting Up")
    logger.info(f"Broker: {args.broker} | Instrument: {args.instrument} | Mode: {args.mode}")
    logger.info("=" * 60)

    # Load configuration
    config = ConfigLoader(args.config)
    config.validate_broker(args.broker)

    # Initialize orchestrator
    orchestrator = TradingOrchestrator(
        broker_name=args.broker,
        instrument=args.instrument,
        mode=args.mode,
        config=config
    )

    # Graceful shutdown handlers
    loop = asyncio.get_event_loop()
    shutdown_event = asyncio.Event()

    def _shutdown_handler(sig_name):
        logger.warning(f"Received signal {sig_name}. Initiating graceful shutdown...")
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _shutdown_handler, sig.name)

    if args.no_schedule:
        logger.info("Schedule bypassed. Starting trading engine immediately.")
        await orchestrator.run(shutdown_event)
    else:
        scheduler = TradingScheduler(orchestrator, shutdown_event)
        await scheduler.run()

    logger.info("AlgoTrader India - Shutdown complete.")


if __name__ == "__main__":
    asyncio.run(main())
