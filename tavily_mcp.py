"""Account-scoped Tavily credentials and remote MCP search. No local MCP daemon."""

import json
import os
import re
import tempfile
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import web_search

KEY_DIR = Path.home() / ".config" / "fish-chat" / "tavily"
LIMIT = 1_500_000
PROTOCOL = "2025-06-18"


class InvalidKey(web_search.SearchError):
    pass


def parse_key(value):
    if not isinstance(value, str) or len(value) > 1024:
        raise ValueError("Enter a Tavily key or remote MCP link.")
    raw = value.strip()
    if raw.startswith("https://"):
        try:
            url = urlsplit(raw)
            params = parse_qs(url.query, keep_blank_values=True, max_num_fields=8)
            keys = params.get("tavilyApiKey", [])
            if (
                url.netloc != "mcp.tavily.com"
                or url.path.rstrip("/") != "/mcp"
                or url.fragment
                or len(keys) != 1
            ):
                raise ValueError
            raw = keys[0]
        except ValueError:
            raise ValueError("Use Tavily’s official remote MCP link.") from None
    if (
        not re.fullmatch(r"tvly-[a-zA-Z0-9_-]{15,240}", raw)
        or "YOUR_API_KEY" in raw.upper()
    ):
        raise ValueError("Enter a real Tavily key or a link containing one.")
    return raw


def _path(profile):
    if not isinstance(profile, str) or not re.fullmatch("[0-9a-f]{64}", profile):
        raise ValueError("Missing verified profile.")
    return KEY_DIR / profile


def configured(profile):
    return bool(profile and _path(profile).is_file())


def read_key(profile):
    if not profile:
        return None
    try:
        return parse_key(_path(profile).read_text(encoding="ascii"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise InvalidKey("Reconnect Tavily in Settings.") from None


def save_key(profile, key):
    target = _path(profile)
    key = parse_key(key)
    KEY_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=KEY_DIR, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(key.encode("ascii"))
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)


def remove_key(profile):
    _path(profile).unlink(missing_ok=True)


def _read(response):
    if response.status in (401, 403):
        raise InvalidKey("Tavily rejected this key. Check it in Settings.")
    if response.status in (429, 432, 433):
        raise web_search.SearchError("Tavily’s usage limit was reached.")
    if response.status not in (200, 202):
        raise web_search.SearchError("Tavily is unavailable right now.")
    data = response.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError
    return data


def verify_key(key):
    # A fixed HTTPS destination and no redirects, including for keys pasted as URLs.
    conn = HTTPSConnection("api.tavily.com", timeout=8)
    try:
        conn.request(
            "GET",
            "/usage",
            headers={"Authorization": "Bearer " + key, "Accept": "application/json"},
        )
        info = json.loads(_read(conn.getresponse()))
        if not isinstance(info, dict) or not ("key" in info or "account" in info):
            raise ValueError
    except (OSError, HTTPException, ValueError, RecursionError):
        raise web_search.SearchError(
            "Couldn’t verify Tavily right now. Try again."
        ) from None
    finally:
        conn.close()


def _rpc(conn, headers, method, params, request_id=None):
    request = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id:
        request["id"] = request_id
    conn.request("POST", "/mcp/", json.dumps(request), headers)
    response = conn.getresponse()
    raw = _read(response).decode("utf-8")
    if method == "initialize":
        session = response.getheader("Mcp-Session-Id")
        if session:
            headers["Mcp-Session-Id"] = session
    if request_id is None:
        return
    if response.getheader("Content-Type", "").startswith("text/event-stream"):
        events = raw.replace("\r\n", "\n").split("\n\n")
        messages = (
            "\n".join(
                l[5:].lstrip() for l in event.splitlines() if l.startswith("data:")
            )
            for event in events
        )
    else:
        messages = (raw,)
    for message in messages:
        if not message:
            continue
        reply = json.loads(message)
        if reply.get("id") != request_id:
            continue
        result = reply.get("result")
        if not isinstance(result, dict) or result.get("isError"):
            raise ValueError
        return result
    raise ValueError


def _call(key, arguments, cancel, *, tool="tavily_search"):
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "Authorization": "Bearer " + key,
    }
    conn = HTTPSConnection("mcp.tavily.com", timeout=10)
    try:
        init = _rpc(
            conn,
            headers,
            "initialize",
            {
                "protocolVersion": PROTOCOL,
                "clientInfo": {"name": "fish-chat", "version": "1.0"},
                "capabilities": {},
            },
            1,
        )
        if init.get("protocolVersion") != PROTOCOL:
            raise ValueError
        headers["MCP-Protocol-Version"] = PROTOCOL
        _rpc(conn, headers, "notifications/initialized", {})
        if cancel.is_set():
            return []
        result = _rpc(
            conn,
            headers,
            "tools/call",
            {"name": tool, "arguments": arguments},
            2,
        )
        payload = result.get("structuredContent")
        if not isinstance(payload, dict):
            payload = json.loads(result["content"][0]["text"])
        rows = payload["results"]
        if not isinstance(rows, list):
            raise ValueError
        return rows
    except (
        OSError,
        HTTPException,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        RecursionError,
    ):
        raise web_search.SearchError("Tavily could not complete this search.") from None
    finally:
        conn.close()


def published_day(value):
    """Normalize a source's estimated publication time to the server's local day."""
    if not isinstance(value, str):
        return None
    try:
        if re.fullmatch(r"\d{4}-\d\d-\d\d", value):
            return date.fromisoformat(value)
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            stamp = parsedate_to_datetime(value)
        return stamp.astimezone().date()
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def search(profile, query, number, today, cancel, *, news=False, current=False):
    key = read_key(profile)
    if not key or cancel.is_set():
        raise InvalidKey("Tavily disconnected.")
    advanced = (number == 1 and today) or number == 2
    args = dict(
        query=query,
        topic="news" if news else "general",
        search_depth="advanced" if advanced else "basic",
        max_results=10,
        include_published_date=True,
        include_raw_content=False,
        include_images=False,
    )
    if today and number == 1:
        # Pad the API's date window for UTC boundaries. Check local dates separately.
        args.update(
            start_date=str(today - timedelta(days=1)),
            end_date=str(today + timedelta(days=1)),
            filter_by_published_date=True,
        )
    elif current and number == 1:
        # Start with recent reporting. Leave subsequent lookups unrestricted so
        # the agent can verify a lead on a long-lived or undated official page.
        args.update(
            start_date=str(date.today() - timedelta(days=45)),
            end_date=str(date.today() + timedelta(days=1)),
            filter_by_published_date=True,
        )
    rows = _call(key, args, cancel)
    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        published = published_day(row.get("published_date"))
        if today and number == 1 and published != today:
            continue
        if published:
            row["published"] = published.isoformat()
        candidates.append(row)
    return web_search._links(candidates, limit=6, characters=850)


def extract(profile, selected, question, cancel):
    # The caller supplies indices into sanitized search results, never a model-written URL.
    key = read_key(profile)
    if not key or cancel.is_set():
        raise InvalidKey("Tavily disconnected.")
    selected = {r["url"]: r for r in selected if r["url"].startswith("https://")}
    if not selected:
        return []
    data = _call(
        key,
        {
            "urls": list(selected),
            "extract_depth": "basic",
            "query": question,
            "format": "text",
            "include_images": False,
        },
        cancel,
        tool="tavily_extract",
    )
    rows = []
    for row in data:
        if not isinstance(row, dict) or not isinstance(row.get("url"), str):
            continue
        old = selected.get(row["url"])
        passage = web_search._plain(row.get("raw_content"), 1600)
        if old and passage:
            rows.append(dict(old, content=passage))
    return rows
