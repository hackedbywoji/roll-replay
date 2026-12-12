"""Assemble a Hugging Face Space folder locally (nothing is uploaded).

Layout written to ``--out`` (default ``../space_build``, outside git):
    app.py, README.md (Space card), requirements.txt,
    src/phase2/*.py, configs/{fusion_pose_crop,split,ultralytics_tracker}.yaml,
    release/{pose_tcn_weights.pt, crop_efficientnet_b0_weights.pt,
             hmm_transitions_train.npy, release.yaml}  (with --with-weights)

Without ``--with-weights`` the app downloads the release files from the
Hub repo in ``BJJ_HF_REPO`` (pin ``BJJ_HF_REVISION``). Publishing is a
separate, manual step.

``--model-out`` also writes the Hub *model* repo folder (the weights repo
the Space downloads from): README.md (from release/MODEL_CARD.md) plus the
four release files.

Run from phase2/:
    python app/build_space.py --out ../space_build [--with-weights] \
        [--model-out ../model_build]
"""

import argparse
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
CONFIGS = ("fusion_pose_crop.yaml", "split.yaml", "ultralytics_tracker.yaml")
RELEASE = ("pose_tcn_weights.pt", "crop_efficientnet_b0_weights.pt",
           "hmm_transitions_train.npy", "release.yaml")


def build(out: str, with_weights: bool = False) -> list:
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "src", "phase2"))
    os.makedirs(os.path.join(out, "configs"))
    copied = []

    def cp(src, dst):
        shutil.copy2(src, dst)
        copied.append(os.path.relpath(dst, out))

    cp(os.path.join(HERE, "app.py"), os.path.join(out, "app.py"))
    cp(os.path.join(HERE, "README.md"), os.path.join(out, "README.md"))
    cp(os.path.join(HERE, "requirements.txt"), os.path.join(out, "requirements.txt"))
    pkg = os.path.join(PHASE2, "src", "phase2")
    for f in sorted(os.listdir(pkg)):
        if f.endswith(".py"):
            cp(os.path.join(pkg, f), os.path.join(out, "src", "phase2", f))
    for f in CONFIGS:
        cp(os.path.join(PHASE2, "configs", f), os.path.join(out, "configs", f))
    rel = os.path.join(PHASE2, "release")
    if with_weights:
        os.makedirs(os.path.join(out, "release"))
        for f in RELEASE:
            cp(os.path.join(rel, f), os.path.join(out, "release", f))
    else:
        # the transition matrix is tiny and frozen: ship it even without weights
        os.makedirs(os.path.join(out, "release"))
        for f in ("hmm_transitions_train.npy", "release.yaml"):
            cp(os.path.join(rel, f), os.path.join(out, "release", f))
    return copied


def build_model_repo(out: str) -> list:
    """Hub model repo folder: model card as README.md + the release files."""
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    rel = os.path.join(PHASE2, "release")
    shutil.copy2(os.path.join(rel, "MODEL_CARD.md"), os.path.join(out, "README.md"))
    copied = ["README.md"]
    for f in RELEASE:
        shutil.copy2(os.path.join(rel, f), os.path.join(out, f))
        copied.append(f)
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.path.join(PHASE2, "..", "..", "space_build"))
    parser.add_argument("--with-weights", action="store_true")
    parser.add_argument("--model-out", default=None,
                        help="also write the Hub model repo folder here")
    args = parser.parse_args()
    for f in build(os.path.abspath(args.out), args.with_weights):
        print(f)
    if args.model_out:
        for f in build_model_repo(os.path.abspath(args.model_out)):
            print("model repo:", f)


if __name__ == "__main__":
    main()
