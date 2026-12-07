"""CLI: install / check the external symbolic engines.

    python -m aegis.provisioning status
    python -m aegis.provisioning install --all
    python -m aegis.provisioning install joern codeql
    python -m aegis.provisioning install semgrep --force
"""

from __future__ import annotations

import argparse
import json
import sys

from aegis.provisioning.installer import TOOLS, install_all, status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="aegis.provisioning", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="show install state of each tool")
    p_status.add_argument("--json", action="store_true", help="machine-readable output")

    p_install = sub.add_parser("install", help="download/install tools into the cache")
    p_install.add_argument("tools", nargs="*", choices=TOOLS + [[]], default=[],
                           help="tools to install (default: prompt to use --all)")
    p_install.add_argument("--all", action="store_true", help="install every known tool")
    p_install.add_argument("--force", action="store_true", help="reinstall even if present")
    p_install.add_argument("--json", action="store_true", help="machine-readable output")

    args = parser.parse_args(argv)

    if args.command == "status":
        report = status()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for tool, info in report.items():
                mark = "OK " if info["installed"] else "-- "
                src = f" [{info['source']}]" if info["source"] else ""
                miss = f" (needs {', '.join(info['missing_prerequisites'])})" if info["missing_prerequisites"] else ""
                print(f"{mark}{tool:8} {info['path'] or 'not installed'}{src}{miss}")
        return 0

    if args.command == "install":
        tools = TOOLS if args.all else [t for t in args.tools if t]
        if not tools:
            parser.error("specify tool names or --all")
        results = install_all(tools, force=args.force)
        if args.json:
            print(json.dumps(results, indent=2))
        else:
            for tool, res in results.items():
                if res["ok"]:
                    print(f"OK  {tool}: {res['path']}")
                else:
                    print(f"ERR {tool}: {res['error']}")
        return 0 if all(r["ok"] for r in results.values()) else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
