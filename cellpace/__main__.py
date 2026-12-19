"""CellPace command-line entry point."""

from omegaconf import DictConfig, OmegaConf

from cellpace.cli.args import setup_argparse
from cellpace.cli.commands import generate, train
from cellpace.utils.config import load_config


def main() -> None:
    parser = setup_argparse()
    args = parser.parse_args()
    if args.command != "train" and args.model != "dif":
        parser.error(f"{args.command} requires --model dif")
    if args.checkpoint is not None and args.command != "generate":
        parser.error("--checkpoint is only valid for generate")

    config = load_config(args.config_file)
    if args.config:
        keys = [item.partition("=")[0] for item in args.config]
        if any("=" not in item for item in args.config) or len(set(keys)) != len(keys):
            parser.error("Use one KEY=VALUE per override, without duplicate keys")
        merged = OmegaConf.merge(config, OmegaConf.from_dotlist(args.config))
        assert isinstance(merged, DictConfig)
        config = merged

    if args.command == "train":
        train(config, args.model)
    elif args.command == "generate":
        generate(config, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()
