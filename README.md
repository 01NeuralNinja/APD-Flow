# APD-Flow

Reference implementation of **APD-Flow: Reward Post-Training for Flow-Matching Image Restoration** (ICLR 2027).

## Setup

Install PyTorch CUDA wheels matching your system first, then install the model requirements file from `requirements/` (also install `requirements/rewards.txt` for training). Download the required pretrained backbone repositories, checkpoints, reward models, and datasets from their official releases.

## Training

Download high-resolution training images from [FFHQ](https://github.com/NVlabs/ffhq-dataset) or [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and list one absolute path per line in a `.txt` file. Training rewards additionally use [RALI](https://github.com/xuanyuzhang21/RALI) and [AdaFace](https://github.com/mk-minchul/AdaFace) (`timm` DINOv2 and `pyiqa` models download automatically).

Configure the paths in a YAML file under `configs/` and launch training:

```bash
python train.py --config configs/<config>.yaml
```

Any option in the config file can be overridden from the command line (run `python train.py --help` to see all options and model choices). Multi-GPU training is supported via `torchrun`:

```bash
torchrun --standalone --nproc-per-node=N train.py --config configs/<config>.yaml
```

## Inference

Pretrained APD-Flow checkpoints are available on the [Releases](https://github.com/01NeuralNinja/APD-Flow/releases) page (place the downloaded `.pt` file under `weights/`).

`infer.py` runs deterministic restoration inference given input and checkpoint paths and saves the restored images:

```bash
python infer.py --config configs/infer.yaml
```

Or specify paths directly from the command line (pass `--base` instead of `--checkpoint` to run the pretrained baseline):

```bash
python infer.py \
  --model <model> \
  --source <upstream_repo_dir> \
  --weights <pretrained_weights_dir> \
  --checkpoint <apd_checkpoint.pt> \
  --input <lq_dir_or_image> \
  --output <output_dir>
```
