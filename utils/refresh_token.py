"""
utils/refresh_token.py
Utility to refresh broker access tokens.

Zerodha access tokens expire at midnight and must be refreshed daily.
This script can be run via cron before market open (e.g. 08:45 IST).

Usage:
    python utils/refresh_token.py --broker zerodha
    python utils/refresh_token.py --broker zerodha --request-token <token_from_browser>

Crontab (run at 08:45 IST = 03:15 UTC):
    15 3 * * 1-5 cd /path/to/algo_trading && python utils/refresh_token.py --broker zerodha >> logs/token_refresh.log 2>&1
"""

import argparse
import json
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config_loader import ConfigLoader
from core.logger import get_logger

logger = get_logger("token_refresh")


def refresh_zerodha(config: ConfigLoader, request_token: str = None):
    """
    Exchange request_token for access_token.
    request_token is obtained by logging in via:
    https://kite.trade/connect/login?api_key=<api_key>&v=3
    After login, the browser redirects to your redirect_url with ?request_token=<token>
    """
    try:
        from kiteconnect import KiteConnect
    except ImportError:
        logger.error("kiteconnect not installed.")
        sys.exit(1)

    cfg = config.get_broker_config("zerodha")
    kite = KiteConnect(api_key=cfg["api_key"])

    if not request_token:
        login_url = kite.login_url()
        print(f"\n→ Open this URL in your browser to get request_token:\n{login_url}\n")
        request_token = input("Paste the request_token here: ").strip()

    try:
        session = kite.generate_session(request_token, api_secret=cfg["api_secret"])
        access_token = session["access_token"]
        logger.info(f"New Zerodha access_token generated successfully.")

        # Update config file
        config_path = Path("config/config.json")
        with open(config_path, "r") as f:
            raw = json.load(f)
        raw["zerodha"]["access_token"] = access_token
        with open(config_path, "w") as f:
            json.dump(raw, f, indent=2)

        # Also export to environment (for current session)
        os.environ["ALGO_ZERODHA_ACCESS_TOKEN"] = access_token
        print(f"\n✓ access_token updated in {config_path}")
        print(f"  Token: {access_token[:20]}...")

    except Exception as e:
        logger.error(f"Zerodha token refresh failed: {e}")
        sys.exit(1)


def refresh_angelone(config: ConfigLoader):
    """
    Angel One tokens are auto-refreshed on each login via TOTP.
    This script just validates the TOTP flow and updates feed_token.
    """
    try:
        from SmartApi import SmartConnect
        import pyotp
    except ImportError:
        logger.error("smartapi-python or pyotp not installed.")
        sys.exit(1)

    cfg = config.get_broker_config("angelone")
    try:
        totp = pyotp.TOTP(cfg["totp_secret"]).now()
        smart = SmartConnect(api_key=cfg["api_key"])
        data = smart.generateSession(cfg["client_id"], cfg["password"], totp)
        if data["status"]:
            logger.info("Angel One session refreshed successfully.")
            feed_token = data["data"]["feedToken"]
            jwt_token = data["data"]["jwtToken"]
            print(f"\n✓ Angel One session active. feed_token starts with: {feed_token[:20]}...")
        else:
            logger.error(f"Angel One refresh failed: {data.get('message')}")
    except Exception as e:
        logger.error(f"Angel One refresh failed: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Broker token refresh utility")
    parser.add_argument("--broker", choices=["zerodha", "angelone", "fyers", "upstox"], required=True)
    parser.add_argument("--request-token", help="Zerodha request_token from browser redirect")
    parser.add_argument("--config", default="config/config.json")
    args = parser.parse_args()

    config = ConfigLoader(args.config)

    if args.broker == "zerodha":
        refresh_zerodha(config, args.request_token)
    elif args.broker == "angelone":
        refresh_angelone(config)
    elif args.broker in ("fyers", "upstox"):
        print(f"Token refresh for {args.broker} requires OAuth2 browser flow.")
        print(f"See broker documentation and update access_token in config/config.json manually.")
    else:
        print(f"Unknown broker: {args.broker}")
        sys.exit(1)


if __name__ == "__main__":
    main()
