#!/usr/bin/env python3
"""Pack a Chrome Trace JSON into a self-contained timeline viewer HTML.

Usage:
  python3 tools/pack_timeline_viewer.py trace.json -o timeline_packed.html

The generated HTML embeds the trace inline (window.EMBEDDED_TRACE) so it works
directly over file:// without fetch, and still accepts drag-and-drop of other
trace JSON files afterwards.
"""
import argparse
import json
from pathlib import Path

DEFAULT_VIEWER = Path(__file__).with_name("timeline_viewer.html")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path, help="Chrome Trace JSON file")
    ap.add_argument("-o", "--out", type=Path, required=True, help="output HTML path")
    ap.add_argument("--viewer", type=Path, default=DEFAULT_VIEWER,
                    help="base timeline_viewer.html template")
    args = ap.parse_args()

    raw = json.loads(args.trace.read_text(encoding="utf-8"))
    # Compact inline JSON, escaping </script to avoid closing the script tag early.
    payload = json.dumps(raw, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")
    template = args.viewer.read_text(encoding="utf-8")
    inject = "<script>window.EMBEDDED_TRACE=" + payload + ";</script>\n</head>"
    if "</head>" not in template:
        raise SystemExit(f"invalid viewer template missing </head>: {args.viewer}")
    out_html = template.replace("</head>", inject, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out_html, encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
