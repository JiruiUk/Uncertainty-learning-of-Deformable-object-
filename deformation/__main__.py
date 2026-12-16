"""Run a forward diagnostic using the published parameters and one example."""

import argparse

import numpy as np

from .model import ROOT, VERSIONS, ideal_information, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=VERSIONS, default="delta_h")
    args = parser.parse_args()
    if args.version == "ideal":
        gram = ideal_information(136)
        print("Matched FEM benchmark, action 136")
        print("Information matrix shape:", gram.shape)
        print("Largest eigenvalue:", np.linalg.eigvalsh(gram)[-1])
        return
    with np.load(ROOT / "examples/object_0423.npz", allow_pickle=False) as log:
        actions = log["actions"]
        observations = log["observations"]
        # Ground truth is used only to evaluate the known-material forward map.
        x = log["truth_x"]
    model = load_model(args.version, actions)
    mean = model.predict(x)
    conditional, cov = model.conditional_prediction(x, observations[:-1])
    print(f"{args.version} | known-material forward check | object 0423")
    print("Press 1: predicted features 0-3", mean[0, :4].round(4))
    print("Press 1: simulated features 0-3", observations[0, :4].round(4))
    print("Press 12: conditional mean 0-3", conditional[:4].round(4))
    print("Press 12: conditional standard deviations 0-3", np.sqrt(cov.diagonal())[:4].round(4))
    print("Use python -m research.runtime for inference without material labels.")
    if args.version in {"direct", "bias"}:
        print("The example uses gravity. This early model was calibrated without gravity.")


if __name__ == "__main__":
    main()
