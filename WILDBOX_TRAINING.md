# Training Cube R-CNN on WildBox (Savanna UAV) Data

End-to-end recipe for fine-tuning Cube R-CNN on the WildBox aerial-UAV
savanna-species dataset (SAM3 2D masks + VGGT 3D pseudo-labels). Two
checkpoints are produced — an unrebalanced *baseline* and a
*rebalanced* (LVIS-style repeat-factor) run — so per-class AP3D can be
compared to quantify the effect of rebalancing on this imbalanced
(zebra-dominant, rhino-sparse) dataset.

All paths below are repo-relative (run from the repo root on the cluster).

## Data layout expected

The prepare script walks each `--source` path and enumerates
`<video>/<seg>/` subdirectories underneath:

```
<source_path>/
  <video_id>/
    <seg_id>/
      frame_NNNNNN.jpg                # image frames
      vggt_results/
        cameras.json                  # per-frame intrinsic + extrinsic
        tracking_summary.json         # per-track world-space 3D state
      sam3_masks/masks/obj_<track>/   # optional; tight 2D bboxes from masks
        frame_NNNNNN.png
```

A `--source` is passed as `path=category_name:category_id`. One source per
species:

```
--source /data/kenya/WildBox_rhino=rhino:1004
--source /data/kenya/WildBox_elephant=elephant:1002
...
```

Category IDs must match those added to `stats.json` (below).

## Cluster setup (one-time)

```bash
git clone <this-repo> omni3d
cd omni3d
git checkout wildbox-training

# standard Omni3D setup (follow README.md / DATA.md)
conda env create -f environment.yml   # or similar
conda activate cubercnn

# Fetch stats.json + reference annotation JSONs (not in the repo).
# See datasets/Omni3D/ for any provided download script; otherwise pull
# stats.json from the Omni3D release artifacts.
bash datasets/Omni3D/download_omni3d_json.sh   # if provided

# Patch stats.json to register the savanna categories (idempotent, keeps a
# .bak on first run).
python tools/patch_stats_for_wildbox.py \
    --stats datasets/Omni3D/stats.json \
    --add giraffe:1000 zebra:1001 elephant:1002 \
          lion:1003 rhino:1004 gazelle:1005 impala:1006
```

## Step 1 — Prepare the Omni3D-style JSON

`prepare_wildbox_dataset.py` reads VGGT's full-precision JSON directly
(not the lossy `kitti_labels/*.txt` export) and emits an Omni3D-schema
JSON at `datasets/Omni3D/WildBox_{train,val}.json`.

```bash
python tools/prepare_wildbox_dataset.py \
    --source /data/kenya/WildBox_rhino=rhino:1004 \
    --source /data/kenya/WildBox_elephant=elephant:1002 \
    --source /data/kenya/WildBox_giraffe=giraffe:1000 \
    --source /data/kenya/WildBox_zebra=zebra:1001 \
    --source /data/kenya/WildBox_lion=lion:1003 \
    --source /data/kenya/WildBox_impala=impala:1006 \
    --source /data/kenya/WildBox_gazelle=gazelle:1005 \
    --split-mode video \
    --val-fraction 0.2 \
    --seed 42
```

Notes:
- `--split-mode video` keeps all segments of a given flight on the same
  side of the train/val split, preventing temporal leakage across
  adjacent segments.
- `--val-fraction 0.2 --seed 42` are the defaults.
- The script prints a per-class instance count table — **write this
  down**; you'll use it to set `REPEAT_THRESHOLD` for the rebalanced run.
- The script is **non-metric safe**: it applies a per-segment scalar so
  median `|Z_cam|` → 1.0 (uniform — centers/dimensions/corners scale
  together, intrinsics unchanged).

## Step 2 — Sanity-check the labels

```bash
python tools/visualize_wildbox_gt.py \
    --json datasets/Omni3D/WildBox_train.json \
    --out  output/wildbox_gt_vis \
    --num  40
```

Green cuboids and red 2D bboxes should wrap the animal, not float above it
or collapse to a point. If they don't, the conversion has an axis /
rotation / scale bug — **do not start training until this passes**.

## Step 3 — Overfit sanity run

Before committing cluster hours, confirm the loss actually decreases:

```bash
python tools/train_net.py \
    --config-file configs/wildbox/CubeRCNN_WildBox_baseline.yaml \
    SOLVER.MAX_ITER 500 \
    SOLVER.IMS_PER_BATCH 2 \
    OUTPUT_DIR output/cubercnn_wildbox_overfit
```

Loss strictly decreasing, no NaNs → proceed.

## Step 4 — Train both runs

### Run A — Baseline (uniform sampler)

```bash
python tools/train_net.py \
    --num-gpus <N> \
    --config-file configs/wildbox/CubeRCNN_WildBox_baseline.yaml \
    OUTPUT_DIR output/cubercnn_wildbox_baseline
```

### Run B — Rebalanced (LVIS-style repeat-factor sampler)

Before launching, tune `DATALOADER.REPEAT_THRESHOLD` based on the per-class
distribution printed in Step 1. Rule of thumb: target the frequency of the
3rd-rarest class so the two rarest classes (likely rhino, lion) are
meaningfully oversampled.

```bash
python tools/train_net.py \
    --num-gpus <N> \
    --config-file configs/wildbox/CubeRCNN_WildBox_rebalanced.yaml \
    OUTPUT_DIR output/cubercnn_wildbox_rebalanced
```

Batch size / LR scaling: the base config uses `IMS_PER_BATCH: 8`,
`BASE_LR: 0.001`. If your cluster allocation supports a larger batch,
scale LR linearly (e.g. `IMS_PER_BATCH: 16, BASE_LR: 0.002`).

## Step 5 — Evaluate

Both configs write a final `model_final.pth`. Re-run with `--eval-only`:

```bash
python tools/train_net.py \
    --num-gpus <N> --eval-only \
    --config-file configs/wildbox/CubeRCNN_WildBox_baseline.yaml \
    MODEL.WEIGHTS output/cubercnn_wildbox_baseline/model_final.pth \
    OUTPUT_DIR output/cubercnn_wildbox_baseline/eval
```

Eval reports `AP3D@{15,25,50}` overall and per-class. The comparison to
make for the paper/demo is **per-class AP3D, rebalanced vs. baseline**.
Expected: rarer classes gain more AP3D than dominant ones.

## Why these config choices

- **`MODEL.WEIGHTS_PRETRAIN` (not `MODEL.WEIGHTS`)**: loads weights only,
  not the optimizer/scheduler state, so our fine-tune LR schedule applies
  from iteration 0.
- **`MODEL.ROI_HEADS.NUM_CLASSES: 50`**: keeps the pretrained classifier
  head shape. The 7 savanna categories occupy the first 7 logit slots via
  the contiguous-id mapping in `register_and_store_model_metadata` — same
  pattern as the Omni3D → WildBox fine-tunes in `ovmono3d`.
- **`MODEL.ROI_CUBE_HEAD.VIRTUAL_DEPTH: False`** + **`LOSS_W_Z: 0.5`**:
  VGGT depth is synthetic (non-metric). We already normalize
  per-segment in the prepare script so median `|Z|` == 1, and we
  down-weight the Z loss so its arbitrary magnitude doesn't dominate
  dims/pose/xy gradients.
- **`INPUT.MIN_SIZE_*` tuned around 294–392**: WildBox frames are
  518 × 294, so we don't need the default Omni3D 256-640 sweep.

## Files
- [configs/wildbox/CubeRCNN_WildBox.yaml](configs/wildbox/CubeRCNN_WildBox.yaml) — base config shared by both runs
- [configs/wildbox/CubeRCNN_WildBox_baseline.yaml](configs/wildbox/CubeRCNN_WildBox_baseline.yaml) — uniform sampler
- [configs/wildbox/CubeRCNN_WildBox_rebalanced.yaml](configs/wildbox/CubeRCNN_WildBox_rebalanced.yaml) — repeat-factor sampler
- [tools/prepare_wildbox_dataset.py](tools/prepare_wildbox_dataset.py)
- [tools/visualize_wildbox_gt.py](tools/visualize_wildbox_gt.py)
- [tools/patch_stats_for_wildbox.py](tools/patch_stats_for_wildbox.py)
