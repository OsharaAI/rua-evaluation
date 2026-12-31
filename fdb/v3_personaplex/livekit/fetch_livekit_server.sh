#!/usr/bin/env bash
# Download the LiveKit server binary into livekit/bin/ (same version as production's
# voice-agent-livekit/docker-compose.yml). Run once by hand.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VER=${LIVEKIT_VERSION:-1.11.0}
TMP=$(mktemp -d)
curl -fsSL -o "$TMP/lk.tgz" \
  "https://github.com/livekit/livekit/releases/download/v${VER}/livekit_${VER}_linux_amd64.tar.gz"
tar -xzf "$TMP/lk.tgz" -C "$TMP"
mkdir -p "$HERE/bin"
install -m 755 "$TMP/livekit-server" "$HERE/bin/livekit-server"
rm -rf "$TMP"
"$HERE/bin/livekit-server" --version
