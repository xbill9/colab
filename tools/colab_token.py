#!/usr/bin/env python3
"""Print a Google access token carrying the `colaboratory` scope, for the Colab API and MCP endpoint.

The token comes from the Colab CLI's own login, which is the credential on this machine that holds
the scope. CLI 0.8 keeps it in the OS keyring; older releases kept it in
`~/.config/colab-cli/token.json`. The keyring is read first, then that file. Set COLAB_CLI_TOKEN to
a token file to use that file instead of either. Plain `gcloud auth application-default login`
grants `cloud-platform` only, and every Colab API method refuses that with
ACCESS_TOKEN_SCOPE_INSUFFICIENT. Sign in once with:

    colab --auth oauth2 sessions

The endpoint also needs a quota project: a Google Cloud project with colaboratory.googleapis.com
enabled, sent as `x-goog-user-project`. It is COLAB_QUOTA_PROJECT when set, else the active gcloud
project (`gcloud config get-value project`):

    gcloud services enable colaboratory.googleapis.com --project <your-project>
    export COLAB_QUOTA_PROJECT=<your-project>

Usage:
    python3 tools/colab_token.py            # the bare token
    python3 tools/colab_token.py --header   # the request headers as JSON, for Claude Code's headersHelper

Register the hosted MCP endpoint in Claude Code with this as its header source:

    claude mcp add-json colab --scope user '{"type": "http",
      "url": "https://colaboratory.googleapis.com/mcp",
      "headersHelper": "COLAB_QUOTA_PROJECT=<your-project> python3 /path/to/colab/tools/colab_token.py --header"}'

The refreshed token is held in memory only; the CLI's stored login is never rewritten.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading

SCOPE = "https://www.googleapis.com/auth/colaboratory"


def quota_project() -> str:
    """COLAB_QUOTA_PROJECT, else the active gcloud project, else none."""
    if os.environ.get("COLAB_QUOTA_PROJECT"):
        return os.environ["COLAB_QUOTA_PROJECT"]
    try:
        out = subprocess.run(["gcloud", "config", "get-value", "project"], capture_output=True, text=True, timeout=20)
        return out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


LEGACY_TOKEN_FILE = pathlib.Path("~/.config/colab-cli/token.json")
# The names google-colab-cli 0.8 stores its login under (colab_cli/auth.py).
KEYRING_SERVICE, KEYRING_USER = "google-colab-cli", "oauth_token"
KEYRING_TIMEOUT = 15.0


def keyring_login() -> str | None:
    """The CLI's login from the OS keyring. A locked keyring can block, so the wait is bounded."""
    try:
        import keyring
    except ImportError:
        return None
    # cron and other bare environments lack the bus address the Linux keyring is reached through.
    if sys.platform == "linux" and "DBUS_SESSION_BUS_ADDRESS" not in os.environ:
        bus = pathlib.Path(f"/run/user/{os.getuid()}/bus")
        if bus.exists():
            os.environ["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    result: dict = {}

    def read() -> None:
        try:
            result["value"] = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
        except Exception as e:  # any backend can raise its own type
            result["error"] = e

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(KEYRING_TIMEOUT)
    if thread.is_alive():
        print(f"OS keyring did not answer in {KEYRING_TIMEOUT:g} s (locked?)", file=sys.stderr)
    elif "error" in result:
        print(f"could not read the OS keyring: {result['error']}", file=sys.stderr)
    return result.get("value")


def stored_login() -> tuple[dict, str]:
    """The saved login and where it came from."""
    override = os.environ.get("COLAB_CLI_TOKEN")
    if not override and (value := keyring_login()):
        return json.loads(value), "the OS keyring"
    path = pathlib.Path(override or LEGACY_TOKEN_FILE).expanduser()
    if not path.is_file():
        where = str(path) if override else f"the OS keyring or {path}"
        sys.exit(f"no Colab CLI login in {where}; run: colab --auth oauth2 sessions")
    return json.loads(path.read_text()), str(path)


def access_token() -> str:
    import google.auth.transport.requests
    from google.auth.exceptions import RefreshError
    from google.oauth2.credentials import Credentials

    info, source = stored_login()
    creds = Credentials.from_authorized_user_info(info)
    if SCOPE not in (creds.scopes or []):
        sys.exit(f"the login in {source} lacks the {SCOPE} scope; run: colab --auth oauth2 sessions")
    try:
        creds.refresh(google.auth.transport.requests.Request())
    except RefreshError as e:
        sys.exit(f"Colab CLI login expired ({e}); run: colab --auth oauth2 sessions")
    return creds.token


def headers() -> dict:
    """Authorization plus the quota project the endpoint requires."""
    h = {"Authorization": f"Bearer {access_token()}"}
    if project := quota_project():
        h["x-goog-user-project"] = project
    return h


def main() -> int:
    if "--header" in sys.argv[1:]:
        print(json.dumps(headers()))
        return 0
    token = access_token()
    print(token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
