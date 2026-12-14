"""Download the ImageNet checkpoints used by the configured architectures."""

import argparse

import torch

from .networks import BACKBONES
from .preprocessing import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Download all supported backbones")
    args = parser.parse_args()
    torch.hub.set_dir(str(ROOT / "models" / "backbones"))
    for name in BACKBONES if args.all else ("ResNet18",):
        weights = BACKBONES[name][1]
        weights.get_state_dict(progress=True, check_hash=True)
        print(f"{name}: {weights.url.rsplit('/', 1)[-1]}")


if __name__ == "__main__":
    main()
