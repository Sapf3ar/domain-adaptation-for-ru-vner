"""Prepare OBD-Memorial training and evaluation data."""

import argparse
from pathlib import Path

from . import cards, lists, mix, prepare
from .visibility.build import build


def main():
    parser = argparse.ArgumentParser(prog="python -m dataset", description=__doc__)
    commands = parser.add_subparsers(required=True)

    release = commands.add_parser("prepare", help="Prepare a Hugging Face download or local scans")
    source = release.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", type=Path, help="Downloaded dataset containing vner/ and labels/")
    source.add_argument("--images", type=Path, help="Original scans for the packaged labels")
    release.add_argument("--output", type=Path, required=True)
    release.set_defaults(run=prepare.unpack)

    review = commands.add_parser("review", help="Rebuild the reviewed training labels")
    review.add_argument("--output", type=Path, required=True, help="New .jsonl.gz file")
    review.set_defaults(run=build)

    crops = commands.add_parser("handwriting", help="Reconstruct handwriting crops with Pillow")
    crops.add_argument("--images", type=Path, required=True)
    crops.add_argument("--output", type=Path, required=True)
    crops.set_defaults(run=handwriting)

    for name, module in (("cards", cards), ("lists", lists), ("mix", mix)):
        command = commands.add_parser(name, help=module.__doc__)
        module.add_arguments(command)
        command.set_defaults(run=module.prepare)

    args = vars(parser.parse_args())
    run = args.pop("run")
    try:
        run(**args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def handwriting(images, output):
    from .handwriting.prepare import prepare

    prepare(images, output)


if __name__ == "__main__":
    main()
