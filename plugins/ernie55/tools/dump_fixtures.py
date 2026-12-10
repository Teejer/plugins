#!/usr/bin/env python3
"""Reference oracle for the ernie55 plugin's parity gate: records the LeanZero reference's logits
for the plugin's OWN conformance fixture, so `parity_gate.zig` compares the plugin's dense F32 arm
against real reference output — never a fabricated golden.

Pack consistency (the mechanism, stated plainly): the pack under test is the plugin's own —
`dump_fixture.zig` (zig build dump-fixture) writes fixture.zig's seeded, deterministic generator's
exact bytes (config.json + model.safetensors). This tool runs the sha-pinned LeanZero reference on
THOSE bytes and records the goldens; `parity_gate.zig` serves the same fixture.zig bytes in memory
and verifies them against meta.json's sha256s at runtime. Reference pack == plugin pack by
construction (one generator), and stale goldens fail the gate by name.

Reference: Mihai-LeanZero/ERNIE-5.5-Flash-Preview-MLX-LeanZero, ernie5_5_mlx/ernie5_5_moe.py
(the plugin's own validation chain — README/NOTICE), sha256-pinned below. The package's
MANIFEST.json carries every file's sha256; all asserted at startup.

Env: a read-only mlx venv — this box: ~/src/sophon-v2-mlx/venv (mlx 0.32.5, mlx_lm 0.32.2).
Nothing is installed. Run:

  zig build dump-fixture
  ./zig-out/bin/ernie55-dump-fixture ~/claude-tmp/ernie55-pr/dump-pack   # the plugin's own bytes
  ~/src/sophon-v2-mlx/venv/bin/python3 tools/dump_fixtures.py \\
      --out fixtures/golden --export-dir ~/claude-tmp/ernie55-pr/dump-pack

Outputs (parity_gate.zig's documented layout, raw little-endian row-major):
  ids_130.bin int32[130] | logits_130.bin f32[130*V] | margins_130.bin f32[130]
  ids_2200.bin, logits_2200.bin, margins_2200.bin   (2200 crosses the DSA indexer gate)
  decode_id.bin int32[1] | logits_step.bin f32[V] | margins_step.bin f32[1]
  meta.json  provenance: shas, seed, geometry, versions, indexer engagement, determinism
"""

import argparse
import dataclasses
import hashlib
import json
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# The pinned reference (README/NOTICE provenance chain: Rapid-MLX fork @ 6dc4a7a of
# Baidu's vLLM-ERNIE @ ba322a56). MANIFEST.json's sha256_written values are asserted too.
REFERENCE_REPO = "Mihai-LeanZero/ERNIE-5.5-Flash-Preview-MLX-LeanZero"
REFERENCE_FILE = "ernie5_5_mlx/ernie5_5_moe.py"
REFERENCE_SHA256 = "cff75fccb16d064eedc0d7531ba8c5257ed74745138acfa39df8caf089001da9"

# The D1 fixture geometry (fixture.zig's `default`, CONFIRMED). If fixture.zig's geometry moves,
# these assertions fail here — the goldens must be re-recorded AND re-reviewed, never silently.
LOCKED_GEOMETRY = {
    "model_type": "ernie5_5_moe",
    "vocab_size": 64, "hidden_size": 256, "intermediate_size": 128,
    "num_hidden_layers": 4, "num_attention_heads": 4, "head_dim": 512,
    "q_lora_rank": 128, "o_groups": 2, "o_lora_rank": 128,
    "sliding_window": 128, "compress_ratios": [128, 128, 128, -2],
    "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
    "moe_intermediate_size": 128, "moe_latent_size": 128,
    "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 8,
    "first_k_dense_replace": 1, "norm_topk_prob": True, "routed_scaling_factor": 3.0,
    "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
    "hybrid_mla_num_attention_heads": 4, "hybrid_mla_kv_lora_rank": 512,
    "hybrid_mla_qk_nope_head_dim": 192, "hybrid_mla_qk_rope_head_dim": 64,
    "hybrid_mla_v_head_dim": 256,
    "index_n_heads": 4, "index_head_dim": 128, "index_topk": 2048,
    "rope_theta": 8000000.0, "compress_rope_theta": 160000.0,
    "max_position_embeddings": 1048576,
    "rope_scaling": {"type": "yarn", "factor": 16.0, "original_max_position_embeddings": 65536,
                     "beta_fast": 32.0, "beta_slow": 1.0},
    "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "multimax": "lm_head",
    "bos_token_id": 1, "eos_token_id": 2,
    "hidden_act": "situ", "scoring_func": "sigmoid", "topk_method": "noaux_tc",
    "n_group": 1, "topk_group": 1, "routed_scaling_factor_learnable": True,
}

PROMPT_SHORT = 130  # forms a closed HCA group at ratio 128: floor(130/128) >= 1
PROMPT_LONG = 2200  # crosses the DSA indexer gate: topk 2048 + window 128 = 2176
ID_LO = 16  # seeded ids avoid the specials (bos 1 / eos 2)
SEED = 0x31337


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spec_tensors(cfg: dict) -> dict:
    """The spec's tensor set (PR #79 comment 7571703611) WITH the two corrections the loader's
    math and the real packs prove (o_gate [OG*OL, QL], wo_b [H, OG*OL]) and the reference's
    rank-1 VHA (U/V [heads, 1]) — the same list fixture.zig emits. {name: shape}."""
    V = cfg["vocab_size"]; H = cfg["hidden_size"]; I = cfg["intermediate_size"]
    NH = cfg["num_attention_heads"]; HD = cfg["head_dim"]; QL = cfg["q_lora_rank"]
    OG = cfg["o_groups"]; OL = cfg["o_lora_rank"]; HC = cfg["hc_mult"]
    MIX = (2 + HC) * HC
    MH = cfg["hybrid_mla_num_attention_heads"]; KV = cfg["hybrid_mla_kv_lora_rank"]
    QN = cfg["hybrid_mla_qk_nope_head_dim"]; QP = cfg["hybrid_mla_qk_rope_head_dim"]
    VH = cfg["hybrid_mla_v_head_dim"]
    IH = cfg["index_n_heads"]; IDI = cfg["index_head_dim"]
    E = cfg["n_routed_experts"]; ML = cfg["moe_latent_size"]; MI = cfg["moe_intermediate_size"]
    t: dict = {}
    t["model.embed_tokens.weight"] = (V, H)
    t["model.norm.weight"] = (H,)
    t["model.hc_head.fn"] = (HC, HC * H)
    t["model.hc_head.base"] = (HC,)
    t["model.hc_head.scale"] = (1,)
    t["lm_head.weight"] = (V, H)
    t["multimax_ranges"] = (4,)
    t["multimax_ts"] = (4,)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        t[p + "attn_norm.weight"] = (H,)
        t[p + "ffn_norm.weight"] = (H,)
        for hc in ("attn_hc", "ffn_hc"):
            t[p + hc + ".fn"] = (MIX, HC * H)
            t[p + hc + ".base"] = (MIX,)
            t[p + hc + ".scale"] = (3,)
        a = p + "attn."
        if cfg["compress_ratios"][i] > 0:  # HCA
            t[a + "wq_a.weight"] = (QL, H)
            t[a + "q_norm.weight"] = (QL,)
            t[a + "wq_b.weight"] = (NH * HD, QL)
            t[a + "wkv.weight"] = (HD, H)
            t[a + "kv_norm.weight"] = (HD,)
            t[a + "wo_a.weight"] = (OG, OL, (NH // OG) * HD)
            t[a + "wo_b.weight"] = (H, OG * OL)          # corrected: grouped width, not OL
            t[a + "o_gate.weight"] = (OG * OL, QL)       # corrected: grouped width, not NH*HD
            t[a + "attn_sink"] = (NH,)
            t[a + "vha.U"] = (NH, 1)                     # reference rank 1
            t[a + "vha.V"] = (NH, 1)
            t[a + "compressor.wkv.weight"] = (HD, H)
            t[a + "compressor.wgate.weight"] = (HD, H)
            t[a + "compressor.ape"] = (cfg["compress_ratios"][i], HD)
            t[a + "compressor.norm.weight"] = (HD,)
        else:  # DSA
            t[a + "q_a_proj.weight"] = (QL, H)
            t[a + "q_a_layernorm.weight"] = (QL,)
            t[a + "q_b_proj.weight"] = (MH * (QN + QP), QL)
            t[a + "kv_a_proj_with_mqa.weight"] = (KV + QP, H)
            t[a + "kv_a_layernorm.weight"] = (KV,)
            t[a + "embed_q.weight"] = (MH, KV, QN)
            t[a + "unembed_out.weight"] = (MH, VH, KV)
            t[a + "o_proj.weight"] = (H, MH * VH)
            t[a + "o_gate.weight"] = (MH * VH, QL)
            t[a + "attn_sink"] = (MH,)
            t[a + "vha.U"] = (MH, 1)
            t[a + "vha.V"] = (MH, 1)
            t[a + "indexer.wq_b.weight"] = (IH * IDI, QL)
            t[a + "indexer.wk.weight"] = (IDI, H)
            t[a + "indexer.weights_proj.weight"] = (IH, H)
            t[a + "indexer.k_norm.weight"] = (IDI,)
            t[a + "indexer.k_norm.bias"] = (IDI,)
        f = p + "ffn."
        if i < cfg["first_k_dense_replace"]:
            t[f + "gate_proj.weight"] = (I, H)
            t[f + "up_proj.weight"] = (I, H)
            t[f + "down_proj.weight"] = (H, I)
        else:
            t[f + "gate.weight"] = (2 * E, H)
            t[f + "gate.routed_scaling_factor_param"] = (E,)
            t[f + "e_score_correction_bias"] = (E,)
            t[f + "latent_norm.weight"] = (ML,)
            t[f + "fc1_latent_proj.weight"] = (ML, H)
            t[f + "fc2_latent_proj.weight"] = (H, ML)
            t[f + "switch_mlp.gate_proj.weight"] = (E, MI, ML)
            t[f + "switch_mlp.up_proj.weight"] = (E, MI, ML)
            t[f + "switch_mlp.down_proj.weight"] = (E, ML, MI)
            t[f + "shared_experts.gate_proj.weight"] = (I, H)
            t[f + "shared_experts.up_proj.weight"] = (I, H)
            t[f + "shared_experts.down_proj.weight"] = (H, I)
    return t


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def margins_of(logits) -> "mx.array":
    """Per-row top-2 logit margin (the Qwen4Ties acquittal input): top1 - top2."""
    import mlx.core as mx
    s = mx.sort(logits, axis=-1)
    return (s[..., -1] - s[..., -2]).astype(mx.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="goldens dir (parity_gate.zig's fixtures/golden)")
    ap.add_argument("--export-dir", required=True, help="the fixture export (zig build dump-fixture; ernie55-dump-fixture <dir>)")
    ap.add_argument("--ref-dir", default=str(Path.home() / "claude-tmp/ernie55-pr/leanzero-ref"),
                    help="dir CONTAINING the ernie5_5_mlx package (default: this box's saved copy)")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    export = Path(args.export_dir).expanduser()
    ref_dir = Path(args.ref_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. the reference: pinned + provenance ──
    model_file = ref_dir / REFERENCE_FILE
    if not model_file.is_file():
        sys.exit(f"dump: reference not found at {model_file} — fetch {REFERENCE_REPO} "
                 f"(ernie5_5_mlx/ package) or pass --ref-dir")
    digest = sha256_file(model_file)
    if digest != REFERENCE_SHA256:
        sys.exit(f"dump: {REFERENCE_FILE} sha256 {digest} != pinned {REFERENCE_SHA256} — wrong reference, stopping")
    manifest = ref_dir / "ernie5_5_mlx" / "MANIFEST.json"
    manifest_shas = {}
    if manifest.is_file():
        man = json.loads(manifest.read_text())
        for entry in man.get("files", []):
            f = ref_dir / entry["file"]
            want = entry.get("sha256_written")
            if f.is_file() and want:
                got = sha256_file(f)
                if got != want:
                    sys.exit(f"dump: {entry['file']} sha256 {got} != MANIFEST {want} — package tampered or stale, stopping")
                manifest_shas[entry["file"]] = got
    print(f"[dump] reference {REFERENCE_FILE} sha256 {digest[:16]}... (pinned; {len(manifest_shas)} MANIFEST files verified)")

    sys.path.insert(0, str(ref_dir))
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten, tree_unflatten
    import ernie5_5_mlx.ernie5_5_moe as ref
    mlx_v = getattr(mx, "__version__", "?")
    mlx_lm_v = getattr(mlx_lm, "__version__", "?")
    if not mlx_v.startswith("0.32"):
        print(f"[dump] WARNING: mlx {mlx_v} is not the 0.32.x this box records goldens with", file=sys.stderr)
    print(f"[dump] mlx {mlx_v}, mlx_lm {mlx_lm_v}")

    # ── 2. the fixture's export: geometry locked, tensor set == the spec ──
    cfg = json.loads((export / "config.json").read_text())
    for k, want in LOCKED_GEOMETRY.items():
        got = cfg.get(k)
        if isinstance(want, float):
            ok = got is not None and abs(float(got) - want) < 1e-9
        else:
            ok = got == want
        if not ok:
            sys.exit(f"dump: fixture config {k}={got!r} != locked D1 geometry {want!r} — "
                     f"fixture.zig's geometry moved; re-derive and re-review the goldens, never widen")
    print(f"[dump] fixture geometry: D1 locked keys verified ({len(LOCKED_GEOMETRY)} keys)")
    assert PROMPT_LONG > cfg["index_topk"] + cfg["sliding_window"], "2200 must cross the indexer gate"
    assert PROMPT_SHORT // 128 >= 1, "130 must form a closed HCA group at ratio 128"

    hdr = read_safetensors_header(export / "model.safetensors")
    pack_shapes = {k: tuple(v["shape"]) for k, v in hdr.items() if k != "__metadata__"}
    spec = spec_tensors(cfg)
    missing = sorted(set(spec) - set(pack_shapes))
    extra = sorted(set(pack_shapes) - set(spec))
    if missing or extra:
        sys.exit(f"dump: pack vs spec mismatch — missing {missing[:5]}, extra {extra[:5]}")
    bad = [(k, spec[k], pack_shapes[k]) for k in spec if tuple(spec[k]) != pack_shapes[k]]
    if bad:
        sys.exit(f"dump: pack shape mismatches: {bad[:5]}")
    print(f"[dump] pack: {len(pack_shapes)} tensors == the spec's set (shapes included)")

    # ── 3. the model: reference fields + the two keys the plugin binds differently ──
    fields = {f.name for f in dataclasses.fields(ref.ModelArgs)}
    red = {k: v for k, v in cfg.items() if k in fields}
    # The reference reads the HCA rope dim at the root qk_rope_head_dim and the DSA q at
    # hybrid_mla_q_lora_rank; the plugin binds the HCA rope at hybrid_mla_qk_rope_head_dim and
    # the DSA q at the root q_lora_rank. Same values, or it runs a different model.
    red["qk_rope_head_dim"] = cfg["hybrid_mla_qk_rope_head_dim"]
    red["hybrid_mla_q_lora_rank"] = cfg["q_lora_rank"]
    model_args = ref.ModelArgs(**red)
    dsa_layers = [i for i in range(model_args.num_hidden_layers) if model_args.is_dsa_layer(i)]
    print(f"[dump] ModelArgs ok; DSA layers {dsa_layers}; first dense {cfg['first_k_dense_replace']}")

    all_weights = mx.load(str(export / "model.safetensors"))
    weights = {name: all_weights[name].astype(mx.float32) for name in sorted(spec)}
    mx.eval(list(weights.values()))

    model = ref.Model(model_args)
    params = dict(tree_flatten(model.parameters()))
    lack = sorted(set(params) - set(weights))
    if lack:
        sys.exit(f"dump: the model has {len(lack)} params the pack lacks: {lack[:5]}")
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    print(f"[dump] model filled: {len(params)} params, all covered by the pack")

    # ── 4. the blocks ──
    rng = np.random.default_rng(SEED)
    V = cfg["vocab_size"]

    def seeded_ids(n: int):
        return mx.array(rng.integers(ID_LO, V, size=(1, n)).astype(np.int32))

    ids130 = seeded_ids(PROMPT_SHORT)
    ids2200 = seeded_ids(PROMPT_LONG)

    # Indexer engagement, recorded from the reference's own selection. Both gated paths
    # (_sparse_prefill for L>1, the gather for L==1) run _attended_rows, and only when the gate
    # S - window > topk is open — so a call IS the engagement. (_selection_mask has no caller.)
    records: list = []
    orig_select = ref.DSAAttention._attended_rows

    def recording_select(self, x, qr, index_keys, mask, offset, S, L):
        records.append((int(S), int(L)))
        return orig_select(self, x, qr, index_keys, mask, offset, S, L)

    ref.DSAAttention._attended_rows = recording_select

    # [130] the closed-group prompt, stateless (a fresh cache each call, as the reference's no-arg path).
    logits130 = model(ids130)
    mx.eval(logits130)
    short_records = list(records)
    assert not short_records, f"the indexer must NOT engage at 130 tokens (got {short_records[:3]})"
    print("[dump] 130 block: indexer inert (0 attended-row gathers) — as the gate arithmetic requires")

    # [2200] the indexer-gate prompt through a fresh cache, then the decode step through the SAME cache.
    records.clear()
    cache = model.make_cache()
    logits2200 = model(ids2200, cache)
    mx.eval(logits2200)
    assert records, "the DSA indexer never engaged at 2200 tokens (the gate did not fire)"
    max_s = max(r[0] for r in records)
    assert max_s == PROMPT_LONG, f"indexer saw {max_s} keys, expected {PROMPT_LONG}"
    prefill_gathers = len(records)
    print(f"[dump] 2200 block: indexer engaged ({prefill_gathers} attended-row gathers, S up to {max_s})")
    decode_id = int(mx.argmax(logits2200[0, -1]))
    logits_step = model(mx.array([[decode_id]]), cache)
    mx.eval(logits_step)
    decode_records = [r for r in records if r[0] > PROMPT_LONG]
    assert decode_records, "the decode step's indexer gather did not run"
    print(f"[dump] decode step: token {decode_id}, indexer engaged at S={max(r[0] for r in decode_records)}")
    ref.DSAAttention._attended_rows = orig_select

    for tag, lg in (("130", logits130), ("2200", logits2200), ("step", logits_step)):
        assert bool(mx.all(mx.isfinite(lg)).item()), f"logits_{tag} is not finite"

    # ── 5. determinism: the 130 block re-run on a FRESH model must be bit-identical ──
    model2 = ref.Model(model_args)
    model2.update(tree_unflatten(list(weights.items())))
    mx.eval(model2.parameters())
    logits130_again = model2(ids130)
    mx.eval(logits130_again)
    assert bool(mx.array_equal(logits130, logits130_again).item()), "the 130 block is not deterministic — goldens would not reproduce"
    print("[dump] determinism: 130 block re-run bit-identical on a fresh model")

    # ── 6. the goldens ──
    def write_bin(name: str, arr, dtype) -> None:
        a = np.asarray(arr).astype(dtype)
        assert a.dtype == dtype, f"{name}: {a.dtype} != {dtype}"
        (out / name).write_bytes(a.tobytes(order="C"))

    def margins(lg) -> "mx.array":
        return margins_of(lg)

    write_bin("ids_130.bin", ids130[0], np.int32)
    write_bin("logits_130.bin", logits130[0], np.float32)
    write_bin("margins_130.bin", margins(logits130[0]), np.float32)
    write_bin("ids_2200.bin", ids2200[0], np.int32)
    write_bin("logits_2200.bin", logits2200[0], np.float32)
    write_bin("margins_2200.bin", margins(logits2200[0]), np.float32)
    write_bin("decode_id.bin", mx.array([decode_id], dtype=mx.int32), np.int32)
    write_bin("logits_step.bin", logits_step[0, 0], np.float32)
    write_bin("margins_step.bin", margins(logits_step[0, 0][None, :]), np.float32)

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference": {
            "repo": REFERENCE_REPO, "file": REFERENCE_FILE, "sha256": REFERENCE_SHA256,
            "manifest_files": manifest_shas,
        },
        "fixture": {
            "config_sha256": sha256_file(export / "config.json"),
            "model_sha256": sha256_file(export / "model.safetensors"),
            "geometry": LOCKED_GEOMETRY,
            "note": "parity_gate.zig verifies the fixture it serves against these two sha256s",
        },
        "ids": {"seed": SEED, "ID_LO": ID_LO, "prompt_short": PROMPT_SHORT, "prompt_long": PROMPT_LONG},
        "decode_id": decode_id,
        "indexer_engagement": {
            "at_130": "inert (0 attended-row gathers — the gate is closed)",
            "at_2200": f"{prefill_gathers} attended-row gathers, S up to {max_s}",
            "decode_step": f"engaged at S={max(r[0] for r in decode_records)}",
        },
        "determinism": "130 block re-run bit-identical on a fresh model",
        "env": {"mlx": mlx_v, "mlx_lm": mlx_lm_v, "python": sys.version.split()[0]},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[dump] wrote {out}/: 9 golden files + meta.json (seed {SEED:#x}, decode token {decode_id})")
    print(f"[dump] fixture shas: config {meta['fixture']['config_sha256'][:16]}... model {meta['fixture']['model_sha256'][:16]}...")


if __name__ == "__main__":
    main()
