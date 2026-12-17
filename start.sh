#!/bin/sh
set -e

mkdir -p /app/data /app/data/plates /app/data/evidence /app/data/outputs /app/uploads /app/models

# Single Uvicorn worker is required because TrafficDetector tracks live playback state and worker threads in memory.
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
