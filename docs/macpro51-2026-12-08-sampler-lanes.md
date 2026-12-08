# The Metal sampler chain on a 64-lane simdgroup — why serve answered garbage

**2026-12-08, macpro51 (Radeon RX 580, Metal 2, macOS 11.7.11).** Engine `strata 0.1.75.1-metal`, branch
`macpro51`, Qwen4 `UD-IQ1_M` + DFlash2, `--spec 6`.

## The symptom

For two days this branch chased "Qwen4 cannot answer a chat turn on this card": the desktop app's
request came back with `finish_reason: length`, empty `content`, and either the question repeated or
multilingual noise, while the same engine, the same prompt ids and the same spec settings produced a
correct answer through the CLI.

## The wrong theory this page replaces

The earlier record (`docs/macpro51-2026-11-23-dflash2.md`, the GUI handoffs of 2026-12-08) put the
fault in the `qwen4exp` forward — the taps fed to the drafter, the target's own argmax, "the model
degenerates on this card". **That was wrong.** The forward is fine:

* `STRATA_DUMP_FIRST_LOGITS` dumps the logits of the distribution for the first generated token, in
  both loops. On the app's own 85-token prompt the CLI's dump and the serve loop's dump agree: same
  argmax (`760`, logit 25.40 vs 25.31), same top-12 set, **KL 1.15e-05**, cosine 0.998.
* With the app's penalty keys on and off, the serve loop's dumps are **bit-identical** (cosine
  1.000000, max |diff| 0, KL 0) while the token the server sent differed. The logits never changed.

So the difference was never the forward pass; it was which token got *picked* from the logits.

## The root cause

`engine/metal/kernels/sample.metal` has two chains:

| chain | kernels | 64-lane mapping | who uses it |
|---|---|---|---|
| plain greedy | `argmax_part`, `argmax_final` | `sg32(tid, sg_)` / `lane32(tid, lane_)` | the CLI (greedy, no penalty flags) |
| the sampler | `samp_part`, `samp_pick` | **raw `sg` / `lane`** | serve (temperature, `penalty_repeat`, `penalty_last_n`) |

This card's simdgroup is 64 lanes wide (Apple silicon's is 32), so with raw indices:

* `tg_argmax` reduces with a tree over the low **32** lane bits, so each part's argmax combined only
  half of each 64-lane group's threads;
* `samp_pick`'s `if (lane == 0) ri[sg] = mn` wrote 4 of the **8** slots it then reads;
* `samp_pick`'s id tie-break used `simd_min`, which scans the whole hardware group and mixed two
  logical 32-lane groups.

That is the same defect class already fixed in `moe.metal` (`a2ad1da3e`), `gr_norm2` (`1c97599ab`) and
the DFlash2 kernels (`8c6645054`) — and it explains the split exactly: the CLI path never runs the
sampler (it is greedy with no penalties, so `window_run` skips `sample_rows` and the in-graph argmax
answers), while the server always sends a temperature and penalties.

## The measurement

Same 85 ids, same engine, through the engine's own `--serve` loop (no `serve/server.py`):

| GEN line keys | before | after |
|---|---|---|
| none (greedy) | 760 | 760 |
| `temperature=0` | 760 | 760 |
| `temperature=0 top_p=0.95 top_k=40` | 760 | 760 |
| `penalty_repeat=1.05 penalty_last_n=64` | 1421, then 0 ("no candidate") | **760** |
| `penalty_repeat=1.0 penalty_last_n=64` (a no-op penalty) | 1421 | **760** |
| `penalty_last_n=64` alone (default repeat 1.0) | 1421 | **760** |
| `temperature=0.6 top_p=0.95 top_k=40` | 0 | **760** |
| the app's full set, 100 tokens | 15 tokens, multilingual noise | **70 tokens, `finish=stop`** |

`STRATA_METAL_SAMPLE_ARGS=1` prints the sampler's effective arguments and its pick, which is what
narrowed it: `greedy_sp=1 flags=6 k=1` with `picked=0` — greedy, penalised, one candidate, and no
finite candidate found.

The app's exact request now answers, with its thinking block closed properly:

```
The user asks why the sky is blue, in one sentence. This is a straightforward factual question
about Rayleigh scattering. I'll give a concise one-sentence answer.
The sky appears blue because molecules in the atmosphere scatter shorter (blue) wavelengths of
sunlight more strongly than longer (red) wavelengths—a phenomenon called Rayleigh scattering.<|im_end|>
```

## The fix (`86af62912`)

* `samp_part` / `samp_pick` take their group and lane from `sg32(tid, sg_)` / `lane32(tid, lane_)`,
  as the argmax kernels next door already did.
* `min32()` is added to the prologue in `engine/metal/src/mtl_rt.mm` beside `sum32` / `max32`, and
  `samp_pick`'s tie-break uses it.
* On a 32-lane GPU all three helpers fold back to the built-ins (`STRATA_SIMD_WIDTH == 32`), so Apple
  silicon compiles to what it compiled to before.

## What this means for the earlier record

* DFlash2 acceptance "0 of 105" and the tap/target-argmax question: on a *greedy* request the sampler
  is skipped, so those counters were not affected by this bug. On a *sampled* request they were
  (the drafted rows' histories and picks came from the same broken chain) — the serve-side acceptance
  numbers in the GUI handoffs should not be read as drafter quality until re-measured with this fix.
* The GPU-wedging `--dn-prep` note and the `--ff 512 --embd 2048` width rule for `expert_parity` are
  unrelated and still stand.

## In the app (verified end to end)

Driven through `Strata.app`'s own UI (`127.0.0.1:47831`), Qwen4 `UD-IQ1_M`, the app's stock request
(`temperature=0.6 top_p=0.95 top_k=40 penalty_repeat=1.05 penalty_last_n=64`):

    Thought for 1m 33s
    The sky appears blue because molecules in the atmosphere scatter shorter-wavelength light (blue)
    more than longer-wavelength light (red), a phenomenon called Rayleigh scattering, directing that
    scattered blue light toward your eyes from all directions.
    97 tokens · 0.6 tok/s · 2m 55s

Screenshots: `docs/qwen4-answer-2026-12-08.png` (the app's own window) and `docs/qwen4-answer-ui.png`
(the same UI rendered in Chrome).  Note that closing the browser tab mid-stream cancels the request
(the server sees STOP), which is why earlier attempts looked like a 19-token failure.

## The sampler's own tests pass

    ./sample_parity        argmax parity, 20 windows with planted ties and the #879 sentinel rows: 0 wrong  PASS
    ./sample_chain_parity  greedy flag == argmax over 12 windows with planted ties: 0 wrong
                           sampled chain vs CPU reference: 1800 rows, 0 mismatches
                           chi-square over 38 kept candidates (39 bins): 41.1 against a limit of 64.2
                           sampler chain parity: PASS

Neither binary is registered in `ctest -N` on this build, so the suite would not have caught this.

## Not run

The CUDA / HIP path (untouched, and `STRATA_SIMD_WIDTH` 32 selects the same built-ins), and the full
`ctest` run after the patch.
