"""A shared MiniCPM loop, with one KV slot per executed decoder block."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import log
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.minicpm5_moe.model import Model
from mlx.utils import tree_flatten

BASE_ID = "openbmb/MiniCPM5-15B-A2.5B-MLX"
BASE_REVISION = "cbc210b38e5af5c0992ac159dd4814ddc68c9239"
BASE_WEIGHTS_SHA256 = "ca6168b04de886fe174293a7d00181f6931d54683daace054a024837663943d1"
DRAFT_ID = "openbmb/MiniCPM5-15B-A2.5B-DSpark"
DRAFT_REVISION = "085c6980b4773cfb99335368ea07603f66559505"
DRAFT_WEIGHTS_SHA256 = "62700e947e58759689945dfb4e216d2d7a2bcb4353b77478b8e7e099b437cbda"
LOOP_FILES = ("loop_config.json", "adapter.safetensors")
DIRECT_FILES = ("direct_config.json", "direct.safetensors")
DIRECT_LAYERS = (15, 19, 23, 27)
DIRECT_RANK = 16


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require_plain_loop(adapter_dir):
    if any((adapter_dir / name).exists() for name in DIRECT_FILES):
        raise ValueError("Use the untreated loop for --adapter and pass Direct weights separately")


def pinned_base_weights(base_dir):
    value = sha256(base_dir / "model.safetensors")
    if value != BASE_WEIGHTS_SHA256:
        raise ValueError("The local base weights differ from the pinned MiniCPM checkpoint")
    return value


@dataclass(frozen=True)
class LoopSpec:
    start: int = 10
    end: int = 14
    rank: int = 32
    initial_blend: float = 0.2
    residual_rms_limit: float = 0.0

    @property
    def width(self):
        return self.end - self.start


class Mixer(nn.Module):
    """Blend the second exit and learn a low-rank correction to its direction."""

    def __init__(self, hidden_size, spec):
        super().__init__()
        self.limit = spec.residual_rms_limit
        self.gate = mx.full((hidden_size,), log(spec.initial_blend / (1 - spec.initial_blend)), dtype=mx.float32)
        self.down = nn.Linear(hidden_size, spec.rank, bias=False)
        self.up = nn.Linear(spec.rank, hidden_size, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def __call__(self, first, second):
        residual = first.astype(mx.float32)
        delta = second.astype(mx.float32) - residual
        update = mx.sigmoid(self.gate) * delta + self.up(self.down(delta))
        if self.limit:
            budget = self.limit * mx.sqrt(mx.mean(mx.square(residual), axis=-1, keepdims=True) + 1e-8)
            magnitude = mx.sqrt(mx.mean(mx.square(update), axis=-1, keepdims=True) + 1e-8)
            update = update * mx.minimum(1, budget / magnitude)
        return (residual + update).astype(first.dtype)


class LoopedMiniCPM(nn.Module):
    def __init__(self, base: Model, spec: LoopSpec = LoopSpec(), *, passes=2):
        super().__init__()
        if not isinstance(base, Model):
            raise TypeError("Expected the native MiniCPM5 MoE model")
        if (not 0 <= spec.start < spec.end < len(base.layers) or spec.rank < 1
                or not 0 < spec.initial_blend < 1 or not 0 <= spec.residual_rms_limit <= 1):
            raise ValueError(f"Invalid loop configuration: {spec}")
        if passes not in (1, 2):
            raise ValueError("passes must be 1 or 2")
        self.base = base.freeze().eval()
        self.spec = spec
        self.passes = passes
        self.mixer = Mixer(base.args.hidden_size, spec)

    @property
    def args(self):
        return self.base.args

    @property
    def model(self):
        return self.base.model

    @property
    def layers(self):
        # DSpark's tap namespace counts original decoder blocks, not executions.
        return self.base.layers

    def make_cache(self):
        return [KVCache() for _ in range(self._slots(self.passes))]

    def _slots(self, passes):
        return len(self.layers) + (self.spec.width if passes == 2 else 0)

    @property
    def suffix_width(self):
        return len(self.layers) - self.spec.end

    def project_logits(self, hidden):
        return self.base.project_logits(hidden)

    def forward_hidden(self, inputs, cache=None, taps=(), *, passes=None, input_embeddings=None, hidden_strength=0.):
        passes = self.passes if passes is None else passes
        if passes not in (1, 2):
            raise ValueError("passes must be 1 or 2")
        if any(not 0 <= index < len(self.layers) for index in taps):
            raise ValueError("DSpark taps must be original decoder layer IDs")
        if cache is not None:
            if len(cache) != self._slots(passes) or any(c.offset != cache[0].offset for c in cache):
                raise ValueError("KV cache does not match the depth or committed prefix")
        if passes == 1:
            if hidden_strength:
                raise ValueError("Hidden guidance requires two passes")
            return self.model(inputs, cache, tuple(taps), input_embeddings)
        hidden, features, _ = self._forward_two(inputs, cache, taps, input_embeddings, hidden_strength=hidden_strength)
        return hidden, features

    def _forward_two(self, inputs, cache, taps, input_embeddings=None, *, hidden_strength=0.):
        h = self.model.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        slots = [None] * self._slots(2) if cache is None else cache
        mask = create_attention_mask(h, slots[0])
        captured = {}
        for index, layer in enumerate(self.layers):
            h = layer(h, mask, slots[index])
            if index in taps:
                captured[index] = h
            if index == self.spec.end - 1:
                first = h
                for repeat in range(self.spec.start, self.spec.end):
                    extra_slot = len(self.layers) + (repeat - self.spec.start)
                    h = self._repeat_layer(repeat, h, mask, slots[extra_slot])
                    if repeat in taps:
                        captured[repeat] = h
                h = self.mixer(first, h)
                if hidden_strength:
                    refined = h.astype(mx.float32)
                    h = (refined + hidden_strength * (refined - first.astype(mx.float32))).astype(h.dtype)
                if index in taps:
                    captured[index] = h
        return self.model.norm(h), tuple(captured[index] for index in taps), first

    def _repeat_layer(self, index, hidden, mask, cache):
        return self.layers[index](hidden, mask, cache)

    def make_contrastive_cache(self):
        if self.passes != 2:
            raise ValueError("LoopCD requires a two-pass target")
        return self.make_cache() + [KVCache() for _ in range(self.suffix_width)]

    def contrastive_hidden(self, inputs, cache):
        """Return the mixed two-pass expert and native one-pass amateur at the same prefix."""
        split = self._slots(2)
        if (self.passes != 2 or len(cache) != split + self.suffix_width
                or any(entry.offset != cache[0].offset for entry in cache)):
            raise ValueError("LoopCD requires aligned target and reference caches")
        expert, _, amateur = self._forward_two(inputs, cache[:split], ())
        reference_slots = cache[split:]
        mask = create_attention_mask(amateur, reference_slots[0])
        for layer, slot in zip(self.layers[self.spec.end:], reference_slots, strict=True):
            amateur = layer(amateur, mask, slot)
        return expert, self.model.norm(amateur)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        hidden, _ = self.forward_hidden(inputs, cache, input_embeddings=input_embeddings)
        return self.project_logits(hidden).astype(mx.float32)

    def capture(self, inputs, cache, layers, last_only=False):
        hidden, taps = self.forward_hidden(inputs, cache, layers)
        if last_only:
            hidden = hidden[:, -1:]
        return self.project_logits(hidden).astype(mx.float32), taps


class Projection(nn.Module):
    def __init__(self, original, in_size, out_size):
        super().__init__()
        self.original = original.freeze()
        self.down = nn.Linear(in_size, DIRECT_RANK, bias=False)
        self.up = nn.Linear(DIRECT_RANK, out_size, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def __call__(self, x):
        original = self.original(x)
        return (original.astype(mx.float32) + self.up(self.down(x.astype(mx.float32)))).astype(original.dtype)


class DirectOverlay(nn.Module):
    def __init__(self, model):
        super().__init__()
        args = model.args
        self.projections = [Projection(model.layers[i].self_attn.o_proj, args.num_attention_heads * args.head_dim,
                                       args.hidden_size) for i in DIRECT_LAYERS]

    def install(self, model):
        for i, projection in zip(DIRECT_LAYERS, self.projections, strict=True):
            model.layers[i].self_attn.o_proj = projection


@contextmanager
def enabled(model, overlay):
    previous = [model.layers[i].self_attn.o_proj for i in DIRECT_LAYERS]
    try:
        if overlay is not None:
            overlay.install(model)
        yield
    finally:
        for i, projection in zip(DIRECT_LAYERS, previous, strict=True):
            model.layers[i].self_attn.o_proj = projection


def read_overlay(model, path, loop_dir, passes):
    path, loop_dir = Path(path), Path(loop_dir)
    config = json.loads((path / DIRECT_FILES[0]).read_text())
    if (config["schema"], config["base_revision"], config["passes"], config["rank"], tuple(config["layers"])) != (
        1, BASE_REVISION, passes, DIRECT_RANK, DIRECT_LAYERS,
    ):
        raise ValueError("Direct checkpoint does not match the requested base or depth")
    if config["loop_sha256"] != {name: sha256(loop_dir / name) for name in LOOP_FILES}:
        raise ValueError("Direct checkpoint does not match the loop adapter")
    if sha256(path / DIRECT_FILES[1]) != config["weights_sha256"]:
        raise ValueError("Direct checkpoint checksum mismatch")
    control = DirectOverlay(model)
    weights = mx.load(str(path / DIRECT_FILES[1]))
    expected = dict(tree_flatten(control.trainable_parameters()))
    if weights.keys() != expected.keys() or any(weights[k].shape != expected[k].shape for k in weights):
        raise ValueError("Direct overlay tensor layout mismatch")
    control.load_weights(list(weights.items()), strict=False)
    mx.eval(control.trainable_parameters())
    return control


def load_target(base_dir, adapter_dir=None, *, passes=2, spec=None):
    base_dir = Path(base_dir)
    if (base_dir / ".upstream-revision").read_text().strip() != BASE_REVISION:
        raise ValueError("Use the pinned MLX checkpoint from fetch")
    if adapter_dir is not None:
        if spec is not None:
            raise ValueError("Use the spec from the adapter manifest")
        adapter_dir = Path(adapter_dir)
        manifest = json.loads((adapter_dir / "loop_config.json").read_text())
        if (manifest["base_model"], manifest["base_revision"], manifest["schema_version"], manifest["passes"]) != (BASE_ID, BASE_REVISION, 1, 2):
            raise ValueError("Adapter is not for the pinned MiniCPM5 MLX base")
        if sha256(adapter_dir / "adapter.safetensors") != manifest["adapter_sha256"]:
            raise ValueError("Adapter checksum mismatch")
        spec = LoopSpec(**manifest["loop"])
    base, tokenizer = load(str(base_dir), lazy=False)
    model = LoopedMiniCPM(base, spec or LoopSpec(), passes=passes)
    if adapter_dir is not None:
        model.mixer.load_weights(str(adapter_dir / "adapter.safetensors"), strict=True)
        if any((adapter_dir / name).exists() for name in DIRECT_FILES):
            read_overlay(model, adapter_dir, adapter_dir, passes).freeze().install(model)
    mx.eval(model.mixer.parameters())
    return model, tokenizer


def save_adapter(model, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapter.safetensors"), dict(tree_flatten(model.mixer.parameters())))
    contract = {
        "schema_version": 1,
        "base_model": BASE_ID,
        "base_revision": BASE_REVISION,
        "loop": asdict(model.spec),
        "passes": 2,
        "adapter_sha256": sha256(out / "adapter.safetensors"),
    }
    (out / "loop_config.json").write_text(json.dumps(contract, indent=2) + "\n")
    return contract
