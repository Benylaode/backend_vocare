#!/bin/sh
set -e

echo "Waiting for database..."
python - <<'PY'
import os, socket, time
from urllib.parse import urlparse

url = os.getenv("DATABASE_URL", "")
parsed = urlparse(url)
host = parsed.hostname or "db"
port = parsed.port or 5432

for _ in range(30):
    try:
        with socket.create_connection((host, port), timeout=2):
            print("Database is reachable.")
            break
    except OSError:
        time.sleep(2)
else:
    raise SystemExit("Database connection timed out.")
PY

echo "Initializing database and seeding data..."
python seed.py

exec "$@"
