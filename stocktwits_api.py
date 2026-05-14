"""Small Stocktwits official API client.

The Stocktwits gateway currently blocks Python HTTP clients from this host with
Cloudflare HTML 403s, while Windows curl reaches the API and returns normal
401/200 responses. Use curl for these Basic Auth requests so auth failures are
real API failures instead of transport-level Cloudflare noise.
"""

import base64
import subprocess
from typing import Dict, Optional, Tuple
from urllib.parse import urlencode

from config import cfg

_AUTH_WARNED = False


def auth_header() -> Optional[str]:
    global _AUTH_WARNED
    if cfg.stocktwits_auth_header:
        token = cfg.stocktwits_auth_header.strip()
        return token if token.lower().startswith("basic ") else f"Basic {token}"
    if cfg.stocktwits_api_user and cfg.stocktwits_api_password:
        raw = f"{cfg.stocktwits_api_user}:{cfg.stocktwits_api_password}".encode("utf-8")
        return f"Basic {base64.b64encode(raw).decode('ascii')}"
    if cfg.stocktwits_api_key:
        token = cfg.stocktwits_api_key.strip()
        return token if token.lower().startswith("basic ") else f"Basic {token}"
    if not _AUTH_WARNED:
        print("[StocktwitsAPI] Disabled - set STOCKTWITS_API_USER/STOCKTWITS_API_PASSWORD "
              "or STOCKTWITS_API_KEY in .env")
        _AUTH_WARNED = True
    return None


def get(path: str, params: Optional[Dict[str, object]] = None,
        timeout: int = 15) -> Tuple[int, str, str]:
    auth = auth_header()
    if not auth:
        return 0, "", ""

    url = f"{cfg.stocktwits_api_base.rstrip('/')}{path}"
    if params:
        url = f"{url}?{urlencode(params)}"

    marker = "\n__ST_STATUS__:%{http_code}\n__ST_TYPE__:%{content_type}"
    result = subprocess.run(
        [
            "curl.exe",
            "-sS",
            "-L",
            "--max-time", str(timeout),
            "-H", f"Authorization: {auth}",
            "-H", "Accept: application/json",
            "-w", marker,
            url,
        ],
        capture_output=True,
        text=True,
        timeout=timeout + 5,
    )
    output = result.stdout
    status_idx = output.rfind("\n__ST_STATUS__:")
    type_idx = output.rfind("\n__ST_TYPE__:")
    if result.returncode != 0 or status_idx == -1 or type_idx == -1:
        err = (result.stderr or output).strip()
        print(f"[StocktwitsAPI] curl error: {err[:160]}")
        return 0, output, ""

    body = output[:status_idx]
    status = int(output[status_idx + len("\n__ST_STATUS__:"):type_idx].strip() or 0)
    content_type = output[type_idx + len("\n__ST_TYPE__:"):].strip()
    return status, body, content_type
