"""Export a continued DSpark projector without copying the frozen model."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from .draft import TAPS, direct_binding, export, read_origin
from .model import BASE_REVISION, DRAFT_REVISION, DRAFT_WEIGHTS_SHA256, sha256

FORMAT = "loopedminicpm-dspark-projector/1"
SHAPE = (2048, 2048 * len(TAPS))


def projector_binding(official, adapter):
    read_origin(official)
    if sha256(official / "model.safetensors") != DRAFT_WEIGHTS_SHA256:
        raise ValueError("Wrong official DSpark source tensors")
    return dict(
        base_revision=BASE_REVISION, draft_revision=DRAFT_REVISION,
        draft_weights_sha256=DRAFT_WEIGHTS_SHA256, draft_config_sha256=sha256(official / "config.json"),
        adapter={name: sha256(adapter / name) for name in ("loop_config.json", "adapter.safetensors")},
        target_direct_files=direct_binding(adapter), taps=TAPS, target_passes=2,
    )


def save_projector(path, weight, binding, *, step, capture_sha256):
    if weight.shape != SHAPE or weight.dtype != mx.bfloat16 or not mx.all(mx.isfinite(weight)).item():
        raise ValueError("Expected a finite BF16 MiniCPM5 DSpark projector")
    info = dict(format=FORMAT, binding=binding, step=step, capture_sha256=capture_sha256)
    pending = path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(pending), {"fc.weight": weight}, {"checkpoint": json.dumps(info, sort_keys=True)})
    pending.replace(path)


def reconstruct(path, official, adapter, out, binding=None):
    if out.exists():
        raise ValueError("Use a fresh directory for the reconstructed DSpark")
    weights, metadata = mx.load(str(path), return_metadata=True)
    info = json.loads(metadata["checkpoint"])
    expected = projector_binding(official, adapter) if binding is None else binding
    if (info["format"] != FORMAT or info["binding"] != expected or weights.keys() != {"fc.weight"}
            or type(info["step"]) is not int or info["step"] < 1):
        raise ValueError("Projector checkpoint does not match the pinned source and target")
    weight = weights["fc.weight"]
    if weight.shape != SHAPE or weight.dtype != mx.bfloat16 or not mx.all(mx.isfinite(weight)).item():
        raise ValueError("Invalid projector tensor")
    return dict(projector_sha256=sha256(path), **info, **export(official, out, adapter, weight))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("projector", "official", "adapter", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    a = parser.parse_args()
    result = reconstruct(a.projector, a.official, a.adapter, a.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
