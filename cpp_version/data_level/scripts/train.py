"""Train a forest using CUDA data-level and optional native ranger node routing."""


import sys
from gpu_common import parser, prepare, train


def main():
    p = parser("Train a CUDA data-level forest with CPU workers and an optional ranger node threshold.")
    args = p.parse_args()
    try:
        data, output = prepare(args, "train")
        train(args, data, output, "cuda")
        print(f"Output: {output}")
        return 0
    except Exception as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
