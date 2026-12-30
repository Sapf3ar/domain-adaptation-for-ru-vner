"""Train or merge adapters for archival field extraction."""

import argparse
from pathlib import Path

from . import merge, training


def parser():
    cli = argparse.ArgumentParser(prog="python -m finetune", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name, description in (
        ("sft", "Supervised fine-tuning"),
        ("grpo", "Group relative policy optimization"),
    ):
        command = commands.add_parser(name, help=description)
        training.add_arguments(command, grpo=name == "grpo")
        command.set_defaults(run=training.run)
    command = commands.add_parser("merge", help="Combine two matching LoRA adapters")
    command.add_argument("--src", type=Path, required=True)
    command.add_argument("--merge", type=Path, required=True, help="Second adapter")
    command.add_argument("--src-weight", type=float, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=merge.run)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
