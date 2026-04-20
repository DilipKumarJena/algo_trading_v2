"""
Configuration loader - reads config.json / .env securely.
Never hardcodes secrets.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv


class ConfigLoader:
    """
    Loads configuration from config.json + .env overlay.
    .env values take precedence (useful for CI/CD secrets injection).
    """

    def __init__(self, config_path: str = "config/config.json"):
        # Load .env file if present (for local dev)
        dotenv_path = Path(config_path).parent / ".env"
        if dotenv_path.exists():
            load_dotenv(dotenv_path)

        self._config: Dict[str, Any] = {}
        self._load_json(config_path)
        self._overlay_env()

    def _load_json(self, path: str):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(p, "r") as f:
            self._config = json.load(f)

    def _overlay_env(self):
        """
        Environment variables override JSON config.
        Convention: ALGO_<SECTION>_<KEY> → config[section][key]
        Example: ALGO_ZERODHA_API_KEY → config["zerodha"]["api_key"]
        """
        prefix = "ALGO_"
        for key, value in os.environ.items():
            if key.startswith(prefix):
                parts = key[len(prefix):].lower().split("_", 1)
                if len(parts) == 2:
                    section, subkey = parts
                    if section not in self._config:
                        self._config[section] = {}
                    self._config[section][subkey] = value

    def get(self, *keys, default=None) -> Any:
        """Dot-path access: config.get('zerodha', 'api_key')"""
        val = self._config
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k, default)
            else:
                return default
        return val

    def get_broker_config(self, broker_name: str) -> Dict[str, Any]:
        cfg = self._config.get(broker_name, {})
        if not cfg:
            raise ValueError(f"No configuration found for broker: {broker_name}")
        return cfg

    def validate_broker(self, broker_name: str):
        cfg = self.get_broker_config(broker_name)
        required_keys = {
            "zerodha": ["api_key", "api_secret", "access_token"],
            "angelone": ["api_key", "client_id", "password", "totp_secret"],
            "fyers": ["client_id", "secret_key", "access_token"],
            "upstox": ["api_key", "api_secret", "access_token"],
        }
        missing = [k for k in required_keys.get(broker_name, []) if not cfg.get(k)]
        if missing:
            raise ValueError(
                f"Missing required config keys for {broker_name}: {missing}. "
                f"Check config/config.json or set ALGO_{broker_name.upper()}_<KEY> env vars."
            )

    @property
    def trading(self) -> Dict[str, Any]:
        return self._config.get("trading", {})

    @property
    def risk(self) -> Dict[str, Any]:
        return self._config.get("risk", {})

    @property
    def data(self) -> Dict[str, Any]:
        return self._config.get("data", {})
