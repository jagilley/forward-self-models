# Forward Self-Models

Code for two papers on *forward self-models* — small networks trained to predict
a neural network's later-layer activations from its earlier-layer activations,
learning an empirical approximation of the computational function that the
intervening layers implement.

| Paper | Directory |
|---|---|
| **Forward Self-Models Learn Empirical Approximations of Neural Network Computation** (Gilley, 2026) | [`forward_self_models/`](forward_self_models/) — reproduction commands below |
| **Forward Self-Model Systems Exhibit Privileged Introspective Access** (Gilley & Claude Opus 5, 2026) | [`introspection/`](introspection/README.md) |

## Setup

All experiments run on [Modal](https://modal.com). Install:

```bash
pip install modal
modal setup  # authenticate
```

Experiments run from the repo root directory. The language experiments read a
tokenized FineWeb-Edu corpus from the Modal volume; prepare it once:

```bash
modal run forward_self_models/prepare_data.py::prepare --n-tokens 10000000
```

## Paper 2: privileged introspective access

See [`introspection/README.md`](introspection/README.md) for the full
reproduction guide. In short:

```bash
# grammar substrate (Random Hierarchy Model)
modal run --detach -m introspection.grammar_battery::confabulation_test --tag main

# language substrate (FineWeb-Edu)
modal run --detach -m introspection.language_battery::confabulation_test --tag main
```

## Paper 1: reproducing the results

### Section 3: 30M GPT + forward model co-training

```bash
# Train 4-layer GPT + 330K-param transformer forward model (post_block0 → post_block1)
modal run forward_self_models/train.py::train \
  --n-tokens 10000000 --n-steps 10000

# MLP forward model baseline (post_embed → post_block1)
modal run forward_self_models/train.py::train \
  --n-tokens 10000000 --n-steps 10000 \
  --fwd-type mlp --predict-from post_embed --predict-to post_block1
```

### Section 3.1: Causal substitution

```bash
modal run forward_self_models/causal_substitution.py::main --n-tokens 10000000
```

### Section 3.2: Capacity scaling

```bash
modal run forward_self_models/scaling_sweep.py::main \
  --n-tokens 10000000 --n-steps 10000 \
  --predict-from post_block0 --predict-to post_block3
```

### Section 3.3: Prediction depth

First train the 77M-parameter GPT:

```bash
modal run --detach forward_self_models/model_scale.py::main \
  --n-tokens 100000000 --n-steps 30000 \
  --n-layer 8 --n-head 8 --n-embd 512
```

Then run the layer gap sweep on frozen activations:

```bash
modal run --detach forward_self_models/prediction_depth.py::main
```

### Section 3.4–3.5: Gauge symmetry and residual structure

```bash
modal run forward_self_models/analyze.py::analyze --n-tokens 10000000
```

### Section 3.6: Behavioral residual structure

```bash
modal run forward_self_models/behavioral_residual.py::main --n-tokens 10000000
```

### Section 4: Scaling to Llama 3.2 1B

```bash
# Step 1: Cache Llama activations (layers 7 → 8, ~800 GB for 100M tokens)
modal run --detach forward_self_models/llama_cache_acts.py::main \
  --n-tokens 100000000 --source-layer 7 --target-layer 8

# Step 2: Train forward model on cached activations
modal run --detach forward_self_models/llama_train_fwd.py::main \
  --source-layer 7 --target-layer 8 \
  --fwd-d-head 128 --fwd-mlp-mult 2 --fwd-use-swiglu \
  --fwd-lr 1e-4 --n-steps 10000
```

### Section 4.1: Causal substitution at Llama scale

```bash
modal run --detach forward_self_models/llama_causal_substitution.py::main \
  --source-layer 7 --target-layer 8 \
  --fwd-d-head 128 --fwd-mlp-mult 2 --fwd-use-swiglu
```

### Section 4.2: Per-head decomposition

```bash
modal run --detach forward_self_models/llama_head_decomposition.py::main \
  --source-layer 7 --target-layer 8 \
  --fwd-d-head 128 --fwd-mlp-mult 2 --fwd-use-swiglu
```

## Architecture

**Main models**:
- **Ours**: 4-layer, 4-head, 256-dim GPT-2 (28.9M params), trained on FineWeb-Edu
- **Llama**: Llama 3.2 1B (1.24B params, frozen; activations cached from 100M tokens)

**Forward models**: Small transformers (1–3% of main model parameters) with compressed attention projections, trained on MSE between predicted and actual later-layer activations.

## File overview (paper 1)

| File | Purpose |
|---|---|
| `model.py` | GPT-2 with `return_intermediates` support, and an optional hook for injecting a forward model's prediction back into the stream (used by paper 2) |
| `prepare_data.py` | Tokenize FineWeb-Edu into the shared `/data/tokens` corpus |
| `forward_model.py` | `ForwardModel` (MLP) and `TransformerForwardModel` |
| `shared.py` | Modal infrastructure |
| `train.py` | Co-training loop (Section 2–3) |
| `analyze.py` | PCA, CKA, attention pattern, weight-space analysis (Section 3.4–3.5) |
| `causal_substitution.py` | Replace block with forward model prediction (Section 3.1) |
| `behavioral_residual.py` | Behavior-conditioned residual analysis (Section 3.6) |
| `scaling_sweep.py` | Forward model capacity scaling (Section 3.2) |
| `prediction_depth.py` | Multi-layer prediction gap sweep (Section 3.3) |
| `model_scale.py` | Train 77M GPT for prediction depth experiment (Section 3.3) |
| `llama_cache_acts.py` | Cache Llama 3.2 1B activations (Section 4) |
| `llama_train_fwd.py` | Train forward model on cached Llama activations (Section 4) |
| `llama_causal_substitution.py` | Causal substitution at Llama scale (Section 4.1) |
| `llama_head_decomposition.py` | Per-head decomposition of Llama layer (Section 4.2) |

## Data

Training data is FineWeb-Edu, streamed and tokenized with the GPT-2 tokenizer (`tiktoken`) by `forward_self_models/prepare_data.py`. Tokenized shards are cached on a Modal volume (`language-reduction-data`) as `shard_{idx:05d}.npy` plus a `meta.npy`, and every experiment in this repository reads them from there.

## Citation

```bibtex
@article{gilley2026forward,
  title={Forward Self-Models Learn Empirical Approximations of Neural Network Computation},
  author={Gilley, Jasper},
  year={2026}
}

@article{gilley2026introspective,
  title={Forward Self-Model Systems Exhibit Privileged Introspective Access},
  author={Claude Opus 5 and Gilley, Jasper},
  year={2026}
}
```

## License

MIT
