"""Simple entrypoint for ECG classification project."""

def main(args=None):
    """Basic CLI entrypoint. Returns 0 on success."""
    import argparse
    parser = argparse.ArgumentParser(description="ECG classification project")
    parser.add_argument("--mode", choices=["train", "evaluate", "infer"], default="train")
    parsed = parser.parse_args(args)
    print(f"Running in mode: {parsed.mode}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
