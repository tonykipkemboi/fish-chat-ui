#!/bin/zsh
# Private Tailscale HTTPS endpoint, forwarded over SSH to the DGX loopback.
set -eu
label=local.fish-chat.phone
port=18908
plist="$HOME/Library/LaunchAgents/$label.plist"
domain="gui/$(id -u)"
case "${1:-status}" in
  up)
    : "${FISH_SSH_HOST:?Provide an SSH host alias for the inference host}"
    if [[ "$FISH_SSH_HOST" == -* || "$FISH_SSH_HOST" == *[^a-zA-Z0-9._-]* ]]; then
      echo "Use a simple SSH alias." >&2
      exit 1
    fi
    [[ ! -e $plist ]] || { echo 'Relay is already installed'; exit 1; }
    if tailscale serve status --json | grep -q '"8908"' || lsof -nPiTCP:$port -sTCP:LISTEN; then
      echo 'Port already in use. Leaving other listeners alone.'
      exit 1
    fi
    mkdir -p "$HOME/Library/LaunchAgents"
    cat >"$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/caffeinate</string><string>-s</string>
    <string>/usr/bin/ssh</string><string>-NT</string>
    <string>-oBatchMode=yes</string><string>-oConnectTimeout=20</string>
    <string>-oServerAliveInterval=15</string><string>-oServerAliveCountMax=3</string>
    <string>-oExitOnForwardFailure=yes</string>
    <string>-L</string><string>127.0.0.1:$port:127.0.0.1:$port</string>
    <string>$FISH_SSH_HOST</string>
  </array>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/$label.log</string>
</dict></plist>
PLIST
    plutil -lint "$plist"
    launchctl bootstrap "$domain" "$plist"
    tailscale serve --bg --https=8908 "http://127.0.0.1:$port"
    ;;
  down)
    [[ -f $plist ]] || exit 1
    if tailscale serve status --json | python3 -c 'import sys,json;sys.exit(0 if any(k.endswith(":8908") and v["Handlers"]["/"].get("Proxy")=="http://127.0.0.1:18908" for k,v in json.load(sys.stdin).get("Web",{}).items()) else 1)'; then
      tailscale serve --https=8908 off
    fi
    launchctl bootout "$domain/$label"
    rm "$plist"
    ;;
  status)
    tailscale serve status
    launchctl print "$domain/$label" | head -12
    ;;
esac
