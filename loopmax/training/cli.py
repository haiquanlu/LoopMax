"""Train a LoopMax attention adapter on indexed conversations."""
import argparse
import json

from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training YAML")
    parser.add_argument("--model-path", dest="target_path", help="Local copy of the pinned target snapshot")
    parser.add_argument("--data-dir", help="Prepared token directory (overrides YAML data_dir)")
    parser.add_argument("--output-dir", help="Directory for metrics and checkpoints (overrides YAML output_dir)")
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--resume", help="Trusted checkpoint or run directory to resume from its latest saved step")
    parser.add_argument("--max-steps", type=int, help="Stop at this optimizer step on the full training schedule")
    parser.add_argument("--check-config", action="store_true", help="Print the resolved recipe")
    args = parser.parse_args(argv)
    overrides = {k: getattr(args, k) for k in ("target_path", "data_dir", "output_dir", "gradient_accumulation_steps")
                 if getattr(args, k) is not None}
    try:
        config = load_config(args.config, overrides, require_paths=not args.check_config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.check_config:
        print(json.dumps(config.to_dict(), indent=2))
        return
    from .train import run

    run(config, resume=args.resume, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
