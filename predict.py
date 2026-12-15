"""Command-line entry point for CryoRMSF."""
import sys
from importlib import import_module


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "raw":
        import_module("inference.predict_raw").main(args[1:])
    else:
        import_module("inference.predict").main(args)


if __name__ == "__main__":
    main()
