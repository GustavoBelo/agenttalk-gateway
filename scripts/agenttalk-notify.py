#!/usr/bin/env python3
"""Post a message (with optional deep-link cards) to an AgentTalk inbox.

Zero dependencies: a Hermes agent can run this as a tool, or import `notify()` from it.
The gateway stores the message in the user's PWA inbox and sends a Web Push notification
to their subscribed devices.

Environment:
  AGENTTALK_URL    base URL of the gateway, e.g. https://voice.example.com
  AGENTTALK_TOKEN  bearer token of a `[[tokens]]` entry that holds the `notify:send` scope

Examples:
  agenttalk-notify.py "Leave now to arrive on time." \\
      --waze "Open in Waze::-23.5505,-46.6333" --tel "Call::+5511999990000"
  agenttalk-notify.py "Your package arrived." --link "Tracking::https://example.com/t/123"

Card options take `Title::value` (add `::Subtitle` for a second line). `--waze` and `--maps`
accept `lat,lon` or a free-text place or address; `--tel` a phone number; `--link` an https URL.
The gateway rejects any other URL scheme.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

LATLON = re.compile(r"^-?\d{1,3}(?:\.\d+)?,-?\d{1,3}(?:\.\d+)?$")


def card(kind: str, title: str, url: str, subtitle: str | None = None) -> dict:
    out = {"title": title, "kind": kind, "url": url}
    if subtitle:
        out["subtitle"] = subtitle
    return out


def waze_card(title: str, place: str, subtitle: str | None = None) -> dict:
    if LATLON.match(place):
        return card("waze", title, f"waze://?ll={place}&navigate=yes", subtitle)
    # Agents usually know a place by name, not coordinates; Waze's universal link geocodes it.
    query = urllib.parse.urlencode({"q": place})
    return card("waze", title, f"https://waze.com/ul?{query}", subtitle)


def maps_card(title: str, place: str, subtitle: str | None = None) -> dict:
    query = urllib.parse.urlencode({"api": "1", "query": place})
    return card("maps", title, f"https://www.google.com/maps/search/?{query}", subtitle)


def tel_card(title: str, number: str, subtitle: str | None = None) -> dict:
    return card("tel", title, f"tel:{number.replace(' ', '')}", subtitle)


def link_card(title: str, url: str, subtitle: str | None = None) -> dict:
    return card("link", title, url, subtitle)


def notify(
    text: str,
    cards: list[dict] | None = None,
    title: str | None = None,
    subject: str | None = None,
    url: str | None = None,
    token: str | None = None,
    timeout: float = 15.0,
) -> dict:
    """Send one notification and return the gateway's JSON answer."""
    base = (url or os.environ.get("AGENTTALK_URL", "")).rstrip("/")
    secret = token or os.environ.get("AGENTTALK_TOKEN", "")
    if not base or not secret:
        raise RuntimeError("set AGENTTALK_URL and AGENTTALK_TOKEN")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme == "https":
        valid_url = bool(parsed.hostname)
    elif parsed.scheme == "http":
        valid_url = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    else:
        valid_url = False
    if not valid_url or parsed.username or parsed.password:
        raise RuntimeError("AGENTTALK_URL must be https:// (http only for localhost)")
    body: dict = {"text": text}
    if cards:
        body["cards"] = cards
    if title:
        body["title"] = title
    if subject:
        body["subject"] = subject
    req = urllib.request.Request(
        f"{base}/v1/notify",
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:500]
        raise RuntimeError(f"gateway answered HTTP {err.code}: {detail}") from None
    except urllib.error.URLError as err:
        raise RuntimeError(f"gateway unreachable: {err.reason}") from None


def _parts(raw: str) -> tuple[str, str, str | None]:
    parts = raw.split("::")
    if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"expected 'Title::value[::Subtitle]', got {raw!r}")
    return parts[0].strip(), parts[1].strip(), (parts[2].strip() if len(parts) > 2 else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("text", help="message text")
    ap.add_argument("--title", help="notification title")
    ap.add_argument("--subject", help="deliver to another configured web user's subject")
    for flag, builder in (
        ("waze", waze_card),
        ("maps", maps_card),
        ("tel", tel_card),
        ("link", link_card),
    ):
        ap.add_argument(f"--{flag}", action="append", default=[], metavar="TITLE::VALUE", type=str)
    args = ap.parse_args(argv)

    cards: list[dict] = []
    try:
        for flag, builder in (
            ("waze", waze_card),
            ("maps", maps_card),
            ("tel", tel_card),
            ("link", link_card),
        ):
            for raw in getattr(args, flag):
                title, value, subtitle = _parts(raw)
                cards.append(builder(title, value, subtitle))
        result = notify(args.text, cards, title=args.title, subject=args.subject)
    except (ValueError, RuntimeError) as err:
        print(f"agenttalk-notify: {err}", file=sys.stderr)
        return 1
    push = result.get("push", {})
    print(
        f"stored {result['message']['id']}; push delivered "
        f"{push.get('delivered', 0)}/{push.get('attempted', 0)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
