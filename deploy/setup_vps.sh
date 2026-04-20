#!/usr/bin/env bash
# deploy/setup_vps.sh
# One-shot setup script for Ubuntu 22.04+ VPS
# Run as root: bash setup_vps.sh
set -euo pipefail

APP_DIR="/opt/algo_trading"
APP_USER="algotrader"
PYTHON_VERSION="3.11"

echo "=== AlgoTrader India - VPS Setup ==="

# 1. System packages
apt-get update -qq
apt-get install -y -qq \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-venv \
    python3-pip \
    git \
    curl \
    htop \
    tmux \
    logrotate \
    ca-certificates

# 2. Create application user (no login shell)
if ! id "$APP_USER" &>/dev/null; then
    useradd --system --shell /usr/sbin/nologin --home-dir "$APP_DIR" "$APP_USER"
    echo "Created user: $APP_USER"
fi

# 3. Create directory structure
mkdir -p \
    "$APP_DIR/logs" \
    "$APP_DIR/data/candles" \
    "$APP_DIR/data/historical" \
    "$APP_DIR/config" \
    "$APP_DIR/deploy"

# 4. Copy application files (assumes script is run from repo root)
cp -r . "$APP_DIR/"
chown -R "$APP_USER:$APP_USER" "$APP_DIR"
chmod 750 "$APP_DIR"
chmod 700 "$APP_DIR/config"  # Restrict config dir

# 5. Python virtual environment
python${PYTHON_VERSION} -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install --upgrade pip wheel
"$APP_DIR/venv/bin/pip" install -r "$APP_DIR/requirements.txt"

# Update service to use venv
sed -i "s|/usr/bin/python3|$APP_DIR/venv/bin/python3|g" "$APP_DIR/deploy/algotrader.service"

# 6. Systemd service
cp "$APP_DIR/deploy/algotrader.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable algotrader

# 7. Logrotate configuration
cat > /etc/logrotate.d/algotrader << 'EOF'
/opt/algo_trading/logs/*.log {
    daily
    rotate 30
    compress
    delaycompress
    missingok
    notifempty
    su algotrader algotrader
    postrotate
        systemctl reload algotrader 2>/dev/null || true
    endscript
}
EOF

# 8. Cron job for daily token refresh (08:45 IST = 03:15 UTC)
CRON_JOB="15 3 * * 1-5 cd $APP_DIR && $APP_DIR/venv/bin/python3 utils/refresh_token.py --broker zerodha >> logs/token_refresh.log 2>&1"
(crontab -u "$APP_USER" -l 2>/dev/null | grep -v refresh_token; echo "$CRON_JOB") | crontab -u "$APP_USER" -

echo ""
echo "=== Setup complete! ==="
echo ""
echo "NEXT STEPS:"
echo "1. Copy your config:   sudo cp /path/to/config.json $APP_DIR/config/config.json"
echo "2. Copy your .env:     sudo cp /path/to/.env $APP_DIR/config/.env"
echo "3. Set permissions:    sudo chown $APP_USER:$APP_USER $APP_DIR/config/*"
echo "4. Restrict .env:      sudo chmod 600 $APP_DIR/config/.env"
echo "5. Start service:      sudo systemctl start algotrader"
echo "6. Watch logs:         sudo journalctl -u algotrader -f"
echo ""
