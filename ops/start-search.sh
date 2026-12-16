#!/usr/bin/env bash
# Run from this project after the normal Spark coordination checks.
set -eu
cd "$(dirname "$0")/.."
image='searxng/searxng@sha256:2c7656ab9a5f6d50783c9345174d126c070de859ac784045b603b90db7effcd0'
if docker container inspect fish-search >/dev/null 2>&1; then
  echo "fish-search already exists. Check docker ps -a --filter name=fish-search." >&2
  exit 1
fi
umask 077
mkdir -p .searxng
python3 - <<'PY'
import secrets
from pathlib import Path
settings = Path("ops/searxng.yml").read_text()
Path(".searxng/settings.yml").write_text(settings.replace("__LOCAL_SECRET__", secrets.token_hex(32)))
PY
docker run -d --name fish-search --restart unless-stopped \
  --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
  --memory 768m --cpus 2 --pids-limit 192 --log-opt max-size=1m --log-opt max-file=1 \
  --env GRANIAN_WORKERS=1 --env GRANIAN_HOST=0.0.0.0 --env GRANIAN_ACCESS_LOG=false \
  --publish 127.0.0.1:18909:8080 \
  --mount "type=bind,src=$PWD/.searxng,dst=/etc/searxng,readonly" \
  --tmpfs "/var/cache/searxng:rw,noexec,nosuid,uid=$(id -u),gid=$(id -g),size=64m" \
  "$image"
