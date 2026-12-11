"""Unified command-line entry point for RimSight (`rimsight <command> [args...]`).

Uses lazy module dispatch so `--help`, `--version`, and `man` return instantaneously
without importing PyTorch, OpenCV, or FastAPI.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

# Direct single-verb commands: cmd -> (module_path, summary)
DIRECT_COMMANDS: dict[str, tuple[str, str]] = {
    "server": ("rimsight.cli.server", "Start 3D perception, ZMQ/UDP broadcast, RPC & Web UI"),
    "live": ("rimsight.cli.live", "Launch local OpenCV preview window and camera discovery"),
    "ctl": ("rimsight.cli.ctl", "Send ZMQ RPC control commands to a running server"),
    "listen": ("rimsight.cli.listen", "Subscribe to and print ZMQ PUB or UDP 3D telemetry"),
    "predict": ("rimsight.cli.predict", "Run offline batch detection on images or directories"),
    "export": ("rimsight.training.export_trt", "Export ONNX and compile native TensorRT FP16 engines"),
}

# Two-level target-scoped commands: cmd -> (group_summary, {target: (module_path, summary)})
TARGET_COMMANDS: dict[str, tuple[str, dict[str, tuple[str, str]]]] = {
    "annotate": (
        "Launch interactive web annotation UI for hoop corners or basketball circles",
        {
            "hoop": ("rimsight.training.annotate_hoop", "Interactive 4-corner backboard annotation UI"),
            "ball": ("rimsight.training.annotate_ball", "Interactive center+radius basketball annotation UI"),
        },
    ),
    "prepare": (
        "Build and clean YOLO26 training datasets",
        {
            "hoop": ("rimsight.training.prepare_hoop", "Multi-source backboard 5-keypoint dataset builder"),
            "ball": ("rimsight.training.prepare_ball", "Multi-source basketball + hard-negative dataset builder"),
        },
    ),
    "train": (
        "Fine-tune YOLO26 detection or pose models",
        {
            "hoop": ("rimsight.training.train_hoop", "Fine-tune backboard/hoop YOLO26s-Pose model"),
            "ball": ("rimsight.training.train_ball", "Fine-tune lightweight basketball YOLO26n model"),
        },
    ),
}


def _get_version() -> str:
    try:
        return importlib.metadata.version("rimsight")
    except importlib.metadata.PackageNotFoundError:
        return "0.7.0"


def _find_man_page() -> Path | None:
    pkg_dir = Path(__file__).resolve().parent.parent
    candidates = [
        pkg_dir / "assets" / "rimsight.1",
        pkg_dir.parent.parent / "docs" / "man" / "rimsight.1",
        Path(sys.prefix) / "share" / "man" / "man1" / "rimsight.1",
        Path.cwd() / "docs" / "man" / "rimsight.1",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _render_roff_plain(roff_text: str) -> str:
    """Minimal roff-to-plain-text fallback when the system `man` binary is unavailable."""
    out: list[str] = []
    for line in roff_text.splitlines():
        if line.startswith(".\\\"") or line.startswith(".TH "):
            continue
        if line.startswith(".SH "):
            out.append("")
            out.append(line[4:].strip().strip('"'))
            out.append("-" * len(out[-1]))
            continue
        if line.startswith(".SS "):
            out.append("")
            out.append(f"  {line[4:].strip().strip('\"')}")
            continue
        if line.startswith(".TP") or line.startswith(".PP"):
            out.append("")
            continue
        if line.startswith(".B "):
            out.append(f"  {line[3:].strip()}")
            continue
        if line.startswith(".BI ") or line.startswith(".BR ") or line.startswith(".IR "):
            out.append("  " + line[4:].replace('"', "").strip())
            continue
        if line.startswith("."):
            continue
        cleaned = re.sub(r"\\f[BIRP]", "", line).replace("\\-", "-").replace("\\&", "")
        out.append(cleaned)
    return "\n".join(out).strip() + "\n"


def _format_top_help() -> str:
    ver = _get_version()
    return (
        f"RimSight {ver} — 3D basketball backboard & ball vision localization suite\n"
        "\n"
        "Usage:\n"
        "  rimsight <command> [options...]\n"
        "  rimsight <annotate|prepare|train> <hoop|ball> [options...]\n"
        "  rimsight man [command]\n"
        "\n"
        "Runtime & Deployment:\n"
        f"  {'server':12s}  {DIRECT_COMMANDS['server'][1]}\n"
        f"  {'live':12s}  {DIRECT_COMMANDS['live'][1]}\n"
        f"  {'ctl':12s}  {DIRECT_COMMANDS['ctl'][1]}\n"
        f"  {'listen':12s}  {DIRECT_COMMANDS['listen'][1]}\n"
        f"  {'predict':12s}  {DIRECT_COMMANDS['predict'][1]}\n"
        f"  {'export':12s}  {DIRECT_COMMANDS['export'][1]}\n"
        "\n"
        "Training & Data:\n"
        f"  {'annotate':12s}  {TARGET_COMMANDS['annotate'][0]} (hoop | ball)\n"
        f"  {'prepare':12s}  {TARGET_COMMANDS['prepare'][0]} (hoop | ball)\n"
        f"  {'train':12s}  {TARGET_COMMANDS['train'][0]} (hoop | ball)\n"
        "\n"
        "Documentation:\n"
        f"  {'man':12s}  Display Unix manual page (also works with `man rimsight`)\n"
        f"  {'help':12s}  Show help for rimsight or a specific subcommand\n"
        "\n"
        "Global Options:\n"
        "  -h, --help     Show this help message and exit\n"
        "  -V, --version  Print RimSight version and exit\n"
        "\n"
        "Run `rimsight <command> --help` or `rimsight man` for detailed documentation.\n"
    )


def _format_group_help(group: str) -> str:
    summary, targets = TARGET_COMMANDS[group]
    lines = [
        f"Usage: rimsight {group} <{'|'.join(targets.keys())}> [options...]",
        "",
        summary,
        "",
        "Targets:",
    ]
    for tgt, (_, desc) in targets.items():
        lines.append(f"  {tgt:10s}  {desc}")
    lines.append("")
    lines.append(f"Run `rimsight {group} <target> --help` for full options.")
    return "\n".join(lines) + "\n"


def _dispatch_module(module_path: str, prog: str, rest: list[str]) -> None:
    mod = importlib.import_module(module_path)
    entry: Callable[[], None] = getattr(mod, "main")
    prev_argv = sys.argv
    sys.argv = [prog, *rest]
    try:
        entry()
    finally:
        sys.argv = prev_argv


def _run_man(args: list[str]) -> int:
    # `rimsight man <subcommand>` prints that subcommand's full `--help`
    if args and args[0] not in ("-h", "--help", "--plain"):
        if args[0] in DIRECT_COMMANDS:
            _dispatch_module(DIRECT_COMMANDS[args[0]][0], f"rimsight {args[0]}", ["--help"])
            return 0
        if args[0] in TARGET_COMMANDS:
            if len(args) >= 2 and args[1] in TARGET_COMMANDS[args[0]][1]:
                _dispatch_module(
                    TARGET_COMMANDS[args[0]][1][args[1]][0],
                    f"rimsight {args[0]} {args[1]}",
                    ["--help"],
                )
                return 0
            print(_format_group_help(args[0]), end="")
            return 0
        print(f"rimsight man: unknown command '{args[0]}'", file=sys.stderr)
        return 2

    if args and args[0] in ("-h", "--help"):
        print("Usage: rimsight man [command] [--plain]\n\nDisplay the RimSight Unix manual page.")
        return 0

    plain_only = "--plain" in args or not sys.stdout.isatty()
    man_file = _find_man_page()
    if man_file is None:
        print(_format_top_help(), end="")
        return 0

    man_bin = shutil.which("man")
    if man_bin and not plain_only:
        res = subprocess.run([man_bin, "-l", str(man_file)])
        return int(res.returncode)
    if man_bin and plain_only:
        env = dict(os.environ)
        env["MANPAGER"] = "cat"
        env["PAGER"] = "cat"
        env["MANWIDTH"] = env.get("MANWIDTH", "88")
        res = subprocess.run([man_bin, "-P", "cat", "-l", str(man_file)], env=env)
        if res.returncode == 0:
            return 0

    print(_render_roff_plain(man_file.read_text(encoding="utf-8")), end="")
    return 0


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in ("-h", "--help"):
        print(_format_top_help(), end="")
        return

    if args[0] in ("-V", "--version"):
        print(f"rimsight {_get_version()}")
        return

    cmd = args[0]
    rest = args[1:]

    if cmd == "help":
        if not rest:
            print(_format_top_help(), end="")
            return
        main([*rest, "--help"])
        return

    if cmd == "man":
        raise SystemExit(_run_man(rest))

    if cmd in DIRECT_COMMANDS:
        mod_path, _ = DIRECT_COMMANDS[cmd]
        _dispatch_module(mod_path, f"rimsight {cmd}", rest)
        return

    if cmd in TARGET_COMMANDS:
        _, targets = TARGET_COMMANDS[cmd]
        if not rest or rest[0] in ("-h", "--help"):
            print(_format_group_help(cmd), end="")
            return
        tgt = rest[0]
        if tgt not in targets:
            print(
                f"rimsight {cmd}: invalid target '{tgt}'. Choose from: {', '.join(targets.keys())}\n"
                f"Run `rimsight {cmd} --help` for usage.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        mod_path, _ = targets[tgt]
        _dispatch_module(mod_path, f"rimsight {cmd} {tgt}", rest[1:])
        return

    print(
        f"rimsight: unknown command '{cmd}'.\nRun `rimsight --help` to list available commands.",
        file=sys.stderr,
    )
    raise SystemExit(2)


if __name__ == "__main__":
    main()
