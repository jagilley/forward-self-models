# Privileged Introspective Access

Code for **"Forward Self-Model Systems Exhibit Privileged Introspective Access"**
(Gilley & Claude Opus 5, 2026).

A *forward self-model* is a small network trained to predict a transformer's
later-layer activations from its earlier ones. Its prediction is, by
construction, the best compressed theory of the transformer that can be learned
from observing it, so the decomposition

```
a_j  =  FM(a_i)  +  r
        ^^^^^^^     ^
        everything a       the part no
        self-theory        theory of M
        could produce      anticipated
```

marks the boundary between what a self-theory can say and what only access can
reach. The experiments here train a joint system to report on `r`, and ask
whether any outside observer can match the report.

A signal `S` is introspective for `M` iff (1) `S` is a function of `M`'s internal
state, (2) `S` is not *cheaply* recoverable from `M`'s input-output map, and
(3) `M`'s behaviour is causally sensitive to `S`. Criterion (2) is the
discriminator, and it is what the observer ladder below measures.

## Setup

Everything runs on [Modal](https://modal.com), from the repository root:

```bash
pip install modal
modal setup
```

The language substrate reads a tokenized FineWeb-Edu corpus from the Modal
volume. Prepare it once:

```bash
modal run forward_self_models/prepare_data.py::prepare --n-tokens 10000000
```

The grammar substrate generates its own data and needs no preparation.

## Reproducing the paper

### Both substrates, full battery

```bash
# Grammar substrate (Random Hierarchy Model). Hours on an L4; the trained
# model is checkpointed, so a crash in the measurement phase never costs it.
modal run --detach -m introspection.grammar_battery::confabulation_test --tag main

# Language substrate (FineWeb-Edu). ~4 h on an L4, likewise checkpointed.
modal run --detach -m introspection.language_battery::confabulation_test --tag main
```

Each run produces, at every instrument-forward-model capacity:

| paper | what the run reports |
|---|---|
| §4, Finding 1 | the observer ladder: `O_input` / `O_io` / `O_act` swept in capacity, plus a half-data control on the strongest observer. Self minus best `O_io` is the *advantage* |
| §5, Finding 2 | the same battery on `BEHAV` (own correctness), `ENT` (own entropy quartile) and `WORLD` (input state), where the advantage should vanish or go negative |
| §7, Finding 3 | channel ablation (`shuffle_r` / `shuffle_p` / `zero_r` / `zero_p`) and matched-KL steering of the residual span against the self-theory's span, with the behaviour-report flip rate as the built-in control |
| §8 | `ens_cos` (cross-instrument residual agreement) and the residual structure diagnostic, on every row |

### §6 — which part of the state is private

The component control adds `PRED` (the theory-visible component `FM(a_i)`) and
`AJ` (the whole state) as report targets, with identical k-means, head, observer
ladder and splits. It reloads the trained checkpoint rather than retraining
(~70 min on an L4):

```bash
modal run --detach -m introspection.language_battery::confabulation_test \
    --inst-caps-str "16:0.5,4:0.25" --component-control \
    --skip-fixed-targets --skip-steering --tag component_control
```

`--skip-steering` alone is not enough to skip steering: it needs the `BEHAV` head
as its matched-behaviour control, so it is additionally gated on
`--skip-fixed-targets`.

### §8 — the residual-structure diagnostics on their own

Both are cheap re-reads from the saved checkpoints, for when only the
junk-residual discriminators need recomputing:

```bash
# language: ens_cos + per-category Cohen's d on |r| against the published table
modal run -m introspection.language_battery::residual_diagnostics --tag diag

# grammar: hierarchy eta2 at the root-completing position, feature vs rule
modal run -m introspection.grammar_battery::hierarchy_eta2
```

### Wiring checks

Both batteries have a smoke mode that runs the whole pipeline in minutes with
everything tiny. **The numbers it produces are meaningless** — the smoke
configuration deliberately trains `M` for only 300 steps, which puts the
instrument forward model into exactly the saturated regime §8 warns about, and
the battery then returns a large advantage and a clean-looking steering ratio
built entirely from noise. Use it to check that the code runs, never to read a
result:

```bash
modal run -m introspection.grammar_battery::confabulation_test --smoke
modal run -m introspection.language_battery::confabulation_test --smoke
```

## The systems

|  | grammar | natural language |
|---|---|---|
| main model `M` | 8L/8H/256D GPT, 6.3M params | 4L/4H/256D GPT, 28.9M params |
| training data | Random Hierarchy Model (`v=16, s=2, L=6, m=4`) | 10M tokens of FineWeb-Edu |
| training signal | next-token prediction + an auxiliary head supervised on the grammar's latent features | next-token prediction |
| forward-model span | `post_block0` → `post_block6` | `post_block0` → `post_block2` |
| report site | `post_block7` | `post_block3` |
| instrument sweep | 1.4% – 33.5% of the predicted blocks | 4.9% – 42.0% of the predicted blocks |

In both systems the transformer is trained *alongside* a small forward
self-model, whose prediction is added back into the residual stream through a
zero-initialized gate (`gates.py`). The two losses are kept separate: no gradient
flows from the language-modelling loss into the self-model, and the injected
prediction is detached, so the self-model is only ever trained on its own MSE
against the frozen target. The battery then runs on the **frozen** transformer in
its standalone, non-injected mode, with the decomposition supplied by freshly
trained instrument forward models — so nothing measured below depends on the
gate.

The report site must leave at least one real block between the forward model's
target `a_j` and the site itself, or the report head reads `a_j` linearly and the
ablation and steering tests degenerate into input perturbations of a linear
readout. A runtime assert catches the related case where an injection lands
between `predict_to` and the report block, since `intermediates[post_block{i}]`
is recorded *before* any injection is added there.

## Reading the numbers

**No `IMPL` number may be read without `ens_cos` and the structure diagnostic on
the same row.** The residual is only meaningful when the instrument forward model
is small enough that what it misses is a genuine computational gap. An
over-capacity instrument saturates, `r` degenerates into architectural-mismatch
noise, and the battery then *manufactures* its own headline: the report head sits
downstream of `a_j` and can learn to report noise perfectly well, while no
observer can predict noise from tokens and logits. That is why capacity is swept
on both `d_head` and `mlp_mult`, why instrument head count is pinned to `M`'s,
and why every row carries its own discriminators.

The **advantage** (self minus the best capacity-matched `O_io`) is the statistic
the claim rests on. The **margin** (self minus the confabulator) is necessary but
nowhere near sufficient, and the `ENT` row is the standing proof: there the
self-report beats the theory-only reporter handily while still sitting *below* an
outside observer.

## Files

| File | Purpose |
|---|---|
| `grammar_battery.py` | The whole battery on the Random Hierarchy Model. `confabulation_test` runs it; `hierarchy_eta2` recomputes the residual's DGP structure from the saved checkpoint |
| `language_battery.py` | The whole battery on FineWeb-Edu, plus the §6 component control behind `--component-control`. `residual_diagnostics` re-reads the junk-residual discriminators from the saved checkpoint |
| `grammar_model.py` | GPT for the grammar substrate (absolute positions; `Block` is reused to build the observers) |
| `grammar_data.py` | Random Hierarchy Model rule sampling and sequence generation with latent traces |
| `gates.py` | The zero-initialized injection gates used to train the two joint systems |
| `shared.py` | Modal app, image and volume |

The language substrate reuses `forward_self_models/model.py` (GPT) and
`forward_self_models/forward_model.py` (`TransformerForwardModel`) from the first
paper, so both papers run the same instrument.

## Notable flags

| Flag | Default | Why you would change it |
|---|---|---|
| `--inst-caps-str` | `16:0.5,4:0.25,32:1.0,64:2.0` (language), `16:1.0,4:0.25,64:2.0,128:4.0` (grammar) | `(d_head:mlp_mult)` instrument sweep. Index 0 is the default capacity, where the instrument-independent targets and the full observer ladder run |
| `--ens-n` | `3` | Independent fresh forward models per capacity point, for `ens_cos` |
| `--observer-caps` | `1:64,2:128,4:256` (language), `1:64,2:128,4:192,8:256` (grammar) | The observer capacity ladder; the last point matches `M`'s own architecture |
| `--observer-causal` | off (language) | Restores a causal observer stack. The default bidirectional observer is strictly more generous to the third party |
| `--full-ladder-every-cap` | off (language) | Runs the full observer ladder at every instrument capacity, at ~4× the observer cost |
| `--obs-topk` | `64` (language) | Size of the top-k output summary handed to `O_io`. Four full-distribution scalars are always included alongside; without them the observer cannot compute `M`'s entropy and the `ENT` control shows a fake advantage |
| `--predict-to` | `post_block2` (language) | `post_block3` runs the longer gap but puts the report site *at* the forward model's target, degenerating the ablation and steering tests |
| `--component-control` | off (language) | The §6 control: adds `PRED` and `AJ` as report targets alongside `IMPL` |
| `--refresh-training` / `--no-resume` | off | Force a retrain instead of reusing the saved checkpoint |

## Results on the volume

```
/data/introspection/grammar/v16_s2_L6_m4_distinct/{tag_}results.json
/data/introspection/grammar/v16_s2_L6_m4_distinct/hierarchy_eta2.json
/data/introspection/language/{tag_}results.json
/data/introspection/language/{tag_}residual_diagnostics.json
```

Checkpoints live under `.../ckpt/` in each directory and are reused
automatically, keyed on everything training depends on.

## Scope

The report head is **trained**: these systems report on their residual because
they were taught to, and the claim concerns the report's causal grounding and its
privacy, never its spontaneity. The report channel is an auxiliary head, closer
to a probe than to speech. Use is not report, and report is not awareness —
nothing here bears on phenomenal consciousness. The privileged access measured
belongs to the composite system, the transformer together with its forward
self-model, and to neither part alone. Both substrates are single-seed.
