# Dataset preparation

| Dataset | Source |
| --- | --- |
| ImageNet-1K | [ILSVRC 2012](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) |
| COCO 2017 | [COCO](https://cocodataset.org/#download) |
| ADE20K | [ADEChallengeData2016](https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/download_ADE20K.sh) |
| Meta-World | [CortexBench](https://github.com/facebookresearch/eai-vc/blob/main/cortexbench/DATASETS.md) |

## ImageNet-1K

Place `ILSVRC2012_img_train.tar`, `ILSVRC2012_img_val.tar` and `ILSVRC2012_devkit_t12.tar.gz` in the same directory:

```sh
python tools/prepare_data.py imagenet --archives /path/to/ilsvrc2012
```

## COCO, ADE20K and Meta-World

```sh
python tools/prepare_data.py coco
python tools/prepare_data.py ade20k
python tools/prepare_data.py metaworld
```

## Directory structure

```text
data/
├── imagenet/{train.lmdb,val.lmdb}
├── coco/
│   ├── train2017/  val2017/
│   └── annotations/{instances_train2017.json,instances_val2017.json}
├── ade/ADEChallengeData2016/
│   ├── images/{training,validation}/
│   └── annotations/{training,validation}/
└── metaworld-expert-v1.0/
    └── <task>-v2-goal-observable.pickle
```
