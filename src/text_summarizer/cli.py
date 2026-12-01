"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import sys

from text_summarizer import __version__
from text_summarizer.io_utils import format_text, read_console, read_text_file, write_output
from text_summarizer.parser import ParseError
from text_summarizer.providers import DEFAULT_PROVIDER, PROVIDERS, ProviderError, get_provider
from text_summarizer.summarizer import summarize

logger = logging.getLogger("text_summarizer")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="summarize",
        description="Summarize short text into a brief summary and 3 bullet-point takeaways.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("-f", "--file", help="path to a .txt file to summarize")
    source.add_argument("-t", "--text", help="text to summarize, passed directly")
    parser.add_argument("-o", "--output", help="save the result to a file (.txt, .md or .json)")
    parser.add_argument(
        "-p",
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help=f"AI provider to use (default: {DEFAULT_PROVIDER})",
    )
    parser.add_argument("-m", "--model", help="override the provider's default model")
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="do not print the result when saving to a file"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    _load_dotenv()

    try:
        if args.file:
            text = read_text_file(args.file)
        elif args.text is not None:
            text = args.text
        else:
            text = read_console()

        provider = get_provider(args.provider, model=args.model)
        logger.debug("Using provider=%s model=%s", provider.name, provider.model)
        result = summarize(text, provider)
    except (ValueError, FileNotFoundError, ProviderError, ParseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130

    if args.output:
        path = write_output(result, args.output)
        print(f"Saved summary to {path}", file=sys.stderr)
    if not (args.output and args.quiet):
        print(format_text(result), end="")
    return 0


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional at runtime
        return
    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
