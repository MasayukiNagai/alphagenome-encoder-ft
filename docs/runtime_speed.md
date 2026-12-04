# Runtime speed settings

Four `runtime` fields make training and scoring faster: mixed precision (`use_amp`, `amp_dtype`), `torch.compile` (`compile`) and cuDNN autotuning (`cudnn_benchmark`). All four are off by default. None changes the model or the checkpoint format, and turning them on did not change results by more than seed-to-seed variation (see [Accuracy](#accuracy)).

## Settings

| Field | Flag | What it does |
|---|---|---|
| `use_amp` | `--use_amp` | Runs forward passes under `torch.autocast` in `amp_dtype`. Training, validation, test scoring and `collect_predictions` all use it. |
| `amp_dtype` | `--amp_dtype {bf16,fp16}` | The autocast dtype; `bf16` by default. `fp16` also scales the loss with `torch.amp.GradScaler`, so that small gradients don't underflow. |
| `compile` | `--compile` | Calls `model.encoder.compile()` at the start of each stage. |
| `cudnn_benchmark` | `--cudnn_benchmark` | Sets `torch.backends.cudnn.benchmark = True`, so cuDNN times its convolution algorithms and keeps the fastest. |

- **fp16 loss scaling.** Each stage creates one `GradScaler`, so the scale carries over between epochs. If a step's gradients overflow, the optimizer step is skipped, and so is the EMA update after it. Gradient clipping runs on the unscaled gradients.
- **compile** works in place (`nn.Module.compile`), so parameter names and `best.pt` are the same as without it. Stage 2 compiles again after LoCon adapters are added. The first steps of each stage are slow while the encoder compiles. That cost is fixed, so short runs (smoke tests, `--subset_frac`) gain little and can end up slower.
- **cudnn_benchmark** makes the algorithm choice depend on timing, so two runs with the same seed can differ in the last digits.

## Which to use

| GPU | Settings | Why |
|---|---|---|
| H100, A100 (bf16-capable) | `--use_amp --compile --cudnn_benchmark` | bf16 needs no loss scaling. |
| V100 (no bf16) | `--use_amp --amp_dtype fp16 --compile --cudnn_benchmark` | Needs a torch build with sm_70 kernels; see below. |

**torch on V100.** Torch 2.15 ships only CUDA 13 builds, and those have no sm_70 kernels. The first CUDA call on a V100 fails with `no kernel image is available for execution on the device`. Use 2.14.1+cu126 in a separate environment:

```bash
uv pip install --python <venv>/bin/python "torch==2.14.1+cu126" \
  --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-first-match
```

## Speed

Time per optimizer step (forward, backward, AdamW) with batch size 128, a 384 bp input and a rank-128 head, on synthetic batches. "Stage 1" has the encoder frozen and only the head training. "LoCon" is stage 2 with rank-128 adapters. "Full" is stage 2 with the whole encoder training. AMP means bf16 on the H100 and fp16 on the V100.

| Settings | H100 stage 1 | H100 LoCon | H100 full | V100 stage 1 | V100 LoCon | V100 full |
|---|---|---|---|---|---|---|
| fp32 | 13.8 ms | 33.5 ms | 44.5 ms | 95.5 ms | 255 ms | 370 ms |
| fp32 + cudnn_benchmark | 13.0 | 29.5 | 40.3 | 68.3 | 175 | 242 |
| fp32 + cudnn_benchmark + compile | 8.4 | 22.5 | 30.6 | 56.3 | 152 | 212 |
| AMP | 12.4 | 27.2 | 34.9 | 39.3 | 95.9 | 122 |
| AMP + cudnn_benchmark | 11.9 | 25.2 | 33.5 | 38.4 | 89.8 | 118 |
| AMP + cudnn_benchmark + compile | **5.5** | **14.2** | — | **23.5** | **58.1** | **76.8** |

- The H100 rows are from H100 NVL cards, except "+ cudnn_benchmark" without compile, which ran on an H100 80GB HBM3.
- The timing script recompiled too often on the AMP + compile "full" row and fell back to eager mode. The V100 value comes from a separate single-GPU run of the same step, without cudnn_benchmark. The H100 value is missing.
- On the H100, all three settings together make stage 1 and LoCon 2.4 to 2.5× faster than fp32. A V100 with all three settings is about 1.7× slower than an H100 in plain fp32.
- Data loading is not the bottleneck at these step times. A real MPRA loader with 4 workers delivers 590 to 980 batches/s, and waiting for data takes under 1% of each step.
- Two V100s with data parallelism (NVLink, global batch 128) were 1.5× faster on stage 1 and LoCon, and 1.2× faster on full fine-tuning. The package doesn't support DDP. To use several GPUs, run one job per GPU.

## Accuracy

The check used a downstream K562 MPRA fine-tune (stage 1, then LoCon r128 + EMA; seeds 42, 43 and 44). It compared H100 bf16 and V100 fp16, both with compile and cudnn_benchmark, against H100 fp32. The metrics were held-out activity Pearson, variant-effect Pearson and saturation-mutagenesis element Pearson.

- Both arms stayed within 1.9 seed-to-seed SDs of the fp32 mean on every metric, and in stage 2 within 1.2 SDs. The differences had no consistent direction. Stage-2 activity r was .9221 (H100 fp32), .9221 (H100 bf16) and .9218 (V100 fp16).
- Inference precision matters even less. Rescoring the fp32 checkpoints under fp16 autocast on a V100 changed the metrics by about 1e-5, against a seed SD of about 1e-3.
- Wall time per run (stage 1 / stage 2): H100 fp32 32 / 37 min, H100 bf16 14.5 / 19.6 min, V100 fp16 about 55 / 65 min.
