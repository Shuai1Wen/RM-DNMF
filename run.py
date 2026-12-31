"""Train on a local NumPy archive or run the synthetic example."""

import argparse
from pathlib import Path
import numpy as np
from rm_dnmf import fit


def example():
    rng = np.random.default_rng(50)
    coords = np.indices((8, 8)).reshape(2, -1).T
    group = (coords[:, 0] >= 4).astype(int) + 2 * (coords[:, 1] >= 4)
    rates = rng.uniform(0.2, 4.0, (4, 80))
    return np.log1p(rng.poisson(rates[group])), coords


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Generate 64 spots and 80 genes")
    source.add_argument("--input", type=Path, help="NPZ with X and coords arrays")
    parser.add_argument("--output", type=Path, help="Write a new NPZ with Z, V and objective")
    parser.add_argument("--ranks", nargs=2, type=int, metavar=("HIDDEN", "OUTPUT"))
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--pretrain-iter", type=int)
    parser.add_argument("--max-iter", type=int, default=200)
    args = parser.parse_args()
    if args.output and (args.output.suffix != ".npz" or args.output.exists()):
        parser.error("Choose a new .npz file for --output.")
    try:
        if args.demo:
            x, coords = example()
        else:
            with np.load(args.input, allow_pickle=False) as data:
                x, coords = data["X"], data["coords"]
        ranks = args.ranks or ((12, 4) if args.demo else (150, 5))
        steps = args.pretrain_iter
        if steps is None:
            steps = 50 if args.demo else 1000
        z, v, history = fit(
            x,
            coords,
            ranks=ranks,
            seed=args.seed,
            sigma=args.sigma,
            pretrain_iter=steps,
            max_iter=args.max_iter,
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as target:
                np.savez_compressed(target, Z=z, V=v, objective=history)
    except (OSError, ValueError, KeyError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(
        f"Z {z.shape}, V {v.shape}, iterations {len(history)}, final objective {history[-1]:.8g}"
    )


if __name__ == "__main__":
    main()
