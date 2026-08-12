# FRKD

FRKD transfers knowledge across heterogeneous modalities by matching sample
relations under Fisher--Rao geometry. The teacher and student features are
mapped independently to probability simplices. Their within-batch relation
matrices share sample-pair indices, so the feature widths and backbone
architectures do not need to match.

This repository contains the public training implementation and the final
configurations for:

- N-ImageNet-1K event classification with VMamba-T and ConvNeXtV2-Nano
- TreeSatAI Sentinel-2 species-20 classification with VMamba-T and
  ConvNeXtV2-Nano
- SUN RGB-D depth-to-RGB scene classification with VMamba-T and
  ConvNeXtV2-Nano
- DSEC semantic segmentation and monocular depth transfer with VMamba-T

Datasets, pretrained models, teacher targets, and trained checkpoints are not
distributed in this repository. Obtain each asset from its owner and follow
its license and access terms.

## Installation

Python 3.10 or newer is required.

```text
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

VMamba is an external dependency. Clone and install the
[official VMamba repository](https://github.com/MzeroMiko/VMamba), including
its selective-scan dependencies, and make its repository root importable. The
default module is `classification.models.vmamba`; override `VMAMBA_MODULE` if
the installed layout exposes `vmamba` under another module name. VMamba code
and weights are intentionally not vendored here.

The teacher feature pipeline uses the gated
[official DINOv3 ViT-7B/16 model](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m).
Accept its terms before requesting the model through Transformers. The
ImageNet linear head and any task-specific linear heads are also external
model assets.

## Repository layout

```text
configs/                 final task configurations
frkd/losses.py           KL and relational Fisher--Rao objectives
frkd/data/               event, paired-manifest, and DSEC datasets
frkd/models/             classification and dense-prediction models
frkd/training/           training and evaluation loops
tools/                   Python-only data and teacher-cache preparation
train.py                 classification entry point
train_dsec.py            DSEC transfer entry point
```

Every configuration is standalone and contains empty path fields. Supply
paths on the command line; do not edit source files to match a machine.

| Task | VMamba-T | ConvNeXtV2-Nano |
| --- | --- | --- |
| N-ImageNet-1K | `configs/nimagenet1k_frkd_vmamba.py` | `configs/nimagenet1k_frkd_convnext.py` |
| TreeSatAI S2 species-20 | `configs/treesatai_s2_frkd_vmamba.py` | `configs/treesatai_s2_frkd_convnext.py` |
| SUN RGB-D depth | `configs/sunrgbd_frkd_vmamba.py` | `configs/sunrgbd_frkd_convnext.py` |
| DSEC semantic | `configs/dsec_semantic_frkd.py` | - |
| DSEC depth | `configs/dsec_depth_frkd.py` | - |

## Paired manifests and teacher targets

The classification preparation tools produce a portable JSON manifest:

```json
{
  "format": "frkd_paired_manifest_v1",
  "classes": ["class-a", "class-b"],
  "records": [
    {
      "sample_id": "class-a/example",
      "teacher_id": "class-a/example",
      "image_path": "relative/student/path",
      "teacher_path": "relative/teacher/path",
      "label_idx": 0,
      "split": "train"
    }
  ]
}
```

Paths are relative to explicit student and teacher dataset roots supplied at
runtime. They never contain a machine-specific absolute prefix or `..` path
segments. `sample_id` identifies the student item, while `teacher_id` selects
the corresponding row in the teacher cache.

Prepare one of the supported datasets:

```text
python tools/prepare_nimagenet.py --event-root <NIMAGENET_ROOT> --image-root <IMAGENET_ROOT> --output <MANIFEST_JSON>
python tools/prepare_treesatai.py --data-root <TREESATAI_ROOT> --assets-dir <TREESATAI_ASSETS> --output <MANIFEST_JSON>
python tools/prepare_sunrgbd.py --data-root <SUNRGBD_ROOT> --output <MANIFEST_JSON>
```

The TreeSatAI tool reproduces the final Sentinel-2 input construction. It uses
B08/B04/B03, computes per-channel percentile scaling on the training subset,
creates a deterministic per-class validation split, and leaves the official
test split separate.

Extract the DINOv3 relation features from `teacher_path`:

```text
python tools/extract_teacher_features.py --manifest <MANIFEST_JSON> --teacher-root <TEACHER_DATA_ROOT> --model facebook/dinov3-vit7b16-pretrain-lvd1689m --output <FEATURE_DIR> --device-map-auto
```

For N-ImageNet-1K, pass the official 1,000-class DINOv3 linear head during
extraction to create `logits.npy` directly:

```text
python tools/extract_teacher_features.py --manifest <MANIFEST_JSON> --teacher-root <IMAGENET_ROOT> --model facebook/dinov3-vit7b16-pretrain-lvd1689m --head <IMAGENET_HEAD> --output <FEATURE_DIR> --splits train --device-map-auto
```

For TreeSatAI and SUN RGB-D, fit the fixed task-specific linear head on the
prepared training split. This emits `head.pt` and logits for every extracted
row, without evaluating or writing result reports:

```text
python tools/train_teacher_head.py --features-dir <FEATURE_DIR> --output <HEAD_DIR>
```

Pack the feature and logit arrays into the memory-mapped teacher cache consumed
by training:

```text
python tools/build_teacher_cache.py --features <FEATURE_DIR>/features.npy --logits <LOGITS_NPY> --sample-ids <FEATURE_DIR>/sample_ids.json --manifest <MANIFEST_JSON> --split train --output <TEACHER_CACHE>
```

Use `<FEATURE_DIR>/logits.npy` when extraction applied an existing head, or
`<HEAD_DIR>/logits.npy` after fitting a task-specific head.

## Classification training

VMamba-T requires an explicit official pretrained backbone checkpoint:

```text
PYTHONPATH=<VMAMBA_ROOT> python train.py --config configs/nimagenet1k_frkd_vmamba.py --student-root <NIMAGENET_ROOT> --teacher-cache <TEACHER_CACHE> --backbone-checkpoint <VMAMBA_T_CHECKPOINT> --output-dir <OUTPUT_DIR>
```

ConvNeXtV2-Nano is provided by `timm`:

```text
python train.py --config configs/nimagenet1k_frkd_convnext.py --student-root <NIMAGENET_ROOT> --teacher-cache <TEACHER_CACHE> --output-dir <OUTPUT_DIR>
```

Manifest-backed tasks use `--student-manifest` instead of `--student-root`:

```text
PYTHONPATH=<VMAMBA_ROOT> python train.py --config configs/treesatai_s2_frkd_vmamba.py --student-manifest <MANIFEST_JSON> --student-root <TREESATAI_ASSETS> --teacher-cache <TEACHER_CACHE> --backbone-checkpoint <VMAMBA_T_CHECKPOINT> --output-dir <OUTPUT_DIR>
```

Launch the N-ImageNet VMamba configuration with multiple GPUs through the
Python distributed entry point so its global relation batch is active:

```text
PYTHONPATH=<VMAMBA_ROOT> python -m torch.distributed.run --nproc_per_node <GPU_COUNT> train.py --config configs/nimagenet1k_frkd_vmamba.py --student-root <NIMAGENET_ROOT> --teacher-cache <TEACHER_CACHE> --backbone-checkpoint <VMAMBA_T_CHECKPOINT> --output-dir <OUTPUT_DIR>
```

Evaluate a saved model without requiring its initialization checkpoint:

```text
PYTHONPATH=<VMAMBA_ROOT> python train.py --config <CONFIG> --student-root <DATA_ROOT> --checkpoint <CHECKPOINT> --evaluate
```

For manifest-backed data, supply both `--student-manifest` and the root that
contains its student paths through `--student-root`. TreeSatAI's official test
split can be selected with `--set VALIDATION_SPLIT=official_test`.

## DSEC transfer

Download DSEC from the [official project](https://dsec.ifi.uzh.ch/) and keep
the original sequence layout. Initialize the dense VMamba backbone from the
trained N-ImageNet FRKD checkpoint:

```text
PYTHONPATH=<VMAMBA_ROOT> python train_dsec.py --config configs/dsec_semantic_frkd.py --data-root <DSEC_ROOT> --backbone-checkpoint <NIMAGENET_FRKD_CHECKPOINT> --output-dir <OUTPUT_DIR>
PYTHONPATH=<VMAMBA_ROOT> python train_dsec.py --config configs/dsec_depth_frkd.py --data-root <DSEC_ROOT> --backbone-checkpoint <NIMAGENET_FRKD_CHECKPOINT> --output-dir <OUTPUT_DIR>
```

Pass `--checkpoint <CHECKPOINT> --evaluate` to evaluate a dense model.

## Data sources

- [N-ImageNet project](https://82magnolia.github.io/n_imagenet/)
- [TreeSatAI archive](https://doi.org/10.5281/zenodo.6598390)
- [SUN RGB-D](https://rgbd.cs.princeton.edu/)
- [DSEC](https://dsec.ifi.uzh.ch/)

## Tests

Run the offline unit suite from the repository root:

```text
python -m unittest discover -s tests -v
```
