#!/bin/bash
# Log in to Docker Hub for this account, on every node (the login is stored in the shared home directory).
# Use a read-only access token: Docker Hub > Account settings > Personal access tokens.
#   bash scripts/docker_hub_login.sh <dockerhub-username>    # prompts for the token, which is never echoed
#   bash scripts/docker_hub_login.sh --check                 # shows the current pull quota
set -euo pipefail

quota() {
  python3 - <<'PY'
import base64, json, pathlib, urllib.request
path = pathlib.Path.home() / '.docker/config.json'
entry = json.loads(path.read_text()).get('auths', {}).get('https://index.docker.io/v1/', {}) if path.exists() else {}
auth = entry.get('auth')
url = 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:ratelimitpreview/test:pull'
headers = {'Authorization': f'Basic {auth}'} if auth else {}
token = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20))['token']
request = urllib.request.Request('https://registry-1.docker.io/v2/ratelimitpreview/test/manifests/latest',
                                 method='HEAD', headers={'Authorization': f'Bearer {token}'})
response = urllib.request.urlopen(request, timeout=20).headers
user = base64.b64decode(auth).decode().split(':')[0] if auth else 'anonymous'
print(f"account: {user}")
print(f"limit: {response.get('ratelimit-limit', 'none reported')}  remaining: {response.get('ratelimit-remaining', 'none reported')}  (w = window in seconds)")
print(f"counted against: {response.get('docker-ratelimit-source', 'unknown')}")
PY
}

if [ "${1:-}" = "--check" ]; then quota; exit 0; fi
USERNAME=${1:?usage: docker_hub_login.sh <dockerhub-username> | --check}

echo "Before login:"; quota
read -rsp "Docker Hub access token for $USERNAME (input hidden): " TOKEN; echo
printf '%s' "$TOKEN" | docker login -u "$USERNAME" --password-stdin
unset TOKEN
chmod 700 "$HOME/.docker"; chmod 600 "$HOME/.docker/config.json"
echo "After login:"; quota
