# MobileMambaV2: Scaling Multi-Receptive Visual Mamba Networks

---

Official [PyTorch](https://pytorch.org/) implementation of **MobileMambaV2: Scaling Multi-Receptive Visual Mamba Networks**, an extended version of [MobileMamba: Lightweight Multi-Receptive Visual Mamba Network (CVPR 2025)](https://github.com/lewandofskee/MobileMamba).

> **Abstract:** Previous research on lightweight models has primarily focused on CNNs and Transformers, while state-space models have recently attracted attention for their linear computational complexity. However, existing lightweight Mamba-based models often exhibit limited inference throughput despite their low FLOPs. We present MobileMambaV2, a family of visual backbones that scale from lightweight to larger models. Our work revisits MobileMamba's Multi-Receptive Field Feature Interaction (MRFFI) module by systematically comparing local and global operators. The resulting MRFFI2 combines window attention and wavelet-enhanced Mamba2 to capture local interactions and long-range dependencies. Building on this module, we adopt a joint scaling strategy for network width, depth, and input resolution. We further investigate DINOv3 feature distillation as an alternative to classification pretraining. Extensive experiments on image classification, dense prediction, and robotic manipulation demonstrate MobileMambaV2's versatility. On ImageNet-1K, MobileMambaV2-S6/B1/B4 gain +0.3/+0.3/+0.2↑ in Top-1 over their MobileMamba counterparts. At larger scales, MobileMambaV2-L3 matches ConvNeXt-L at 84.3 Top-1 with 1.68× the throughput. When employing DINOv3 distillation, MobileMambaV2-B improves Mask R-CNN bAP by +0.9↑ over MobileMamba-B1. For robotic manipulation on Meta-World, the distilled L1 model reaches a success rate of 85.3, surpassing VMamba-T by +7.8↑.

![MobileMambaV2 architecture and downstream results](assets/overview.png)

---

# Main results

## Image Classification on ImageNet-1K

| Model | #Params | FLOPs | Resolution | Top-1 | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-T1 | 5.0M | 162M | 192×192 | 69.3 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t1.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1/mobilemambav2_t1.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1/mobilemambav2_t1.txt) |
| MobileMambaV2-T1† | 5.0M | 162M | 192×192 | 73.1 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t1s.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1s/mobilemambav2_t1s.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1s/mobilemambav2_t1s.txt) |
| MobileMambaV2-T2 | 9.2M | 285M | 192×192 | 74.1 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t2.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2/mobilemambav2_t2.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2/mobilemambav2_t2.txt) |
| MobileMambaV2-T2† | 9.2M | 285M | 192×192 | 77.2 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t2s.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2s/mobilemambav2_t2s.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2s/mobilemambav2_t2s.txt) |
| MobileMambaV2-T4 | 14.6M | 452M | 192×192 | 76.4 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t4.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4/mobilemambav2_t4.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4/mobilemambav2_t4.txt) |
| MobileMambaV2-T4† | 14.6M | 452M | 192×192 | 79.1 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t4s.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4s/mobilemambav2_t4s.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4s/mobilemambav2_t4s.txt) |
| MobileMambaV2-S6 | 15.4M | 706M | 224×224 | 78.3 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/s6.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6/mobilemambav2_s6.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6/mobilemambav2_s6.txt) |
| MobileMambaV2-S6† | 15.4M | 706M | 224×224 | 80.8 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/s6s.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6s/mobilemambav2_s6s.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6s/mobilemambav2_s6s.txt) |
| MobileMambaV2-B1 | 17.8M | 1219M | 256×256 | 80.2 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b1.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1/mobilemambav2_b1.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1/mobilemambav2_b1.txt) |
| MobileMambaV2-B1† | 17.8M | 1219M | 256×256 | 82.4 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b1s.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1s/mobilemambav2_b1s.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1s/mobilemambav2_b1s.txt) |
| MobileMambaV2-B2 | 17.8M | 2738M | 384×384 | 81.8 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b2.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2/mobilemambav2_b2.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2/mobilemambav2_b2.txt) |
| MobileMambaV2-B2† | 17.8M | 2738M | 384×384 | 83.3 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b2s.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2s/mobilemambav2_b2s.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2s/mobilemambav2_b2s.txt) |
| MobileMambaV2-B4 | 17.8M | 4875M | 512×512 | 82.7 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b4.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4/mobilemambav2_b4.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4/mobilemambav2_b4.txt) |
| MobileMambaV2-B4† | 17.8M | 4875M | 512×512 | 83.7 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b4s.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4s/mobilemambav2_b4s.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4s/mobilemambav2_b4s.txt) |
| MobileMambaV2-L1 | 32.2M | 4.9G | 384×384 | 82.7 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/l1.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L1/mobilemambav2_l1.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L1/mobilemambav2_l1.txt) |
| MobileMambaV2-L2 | 60.4M | 9.1G | 384×384 | 83.6 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/l2.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L2/mobilemambav2_l2.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L2/mobilemambav2_l2.txt) |
| MobileMambaV2-L3 | 132.9M | 34.2G | 512×512 | 84.3 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/l3.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L3/mobilemambav2_l3.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L3/mobilemambav2_l3.txt) |

## DINOv3 Feature Distillation

<table>
<thead>
<tr><th width="300">Model</th><th width="120">#Params</th><th width="180">k-NN Top-1<br>256×256</th><th width="180">k-NN Top-1<br>512×512</th><th width="140">Checkpoint</th><th width="70">Log</th></tr>
</thead>
<tbody>
<tr><td>MobileMambaV2&#8209;B‡</td><td>17.4M</td><td>78.6</td><td>79.2</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/B/mobilemambav2_b_dinov3.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/B/mobilemambav2_b_dinov3.txt">log</a></td></tr>
<tr><td>MobileMambaV2&#8209;L1‡</td><td>31.6M</td><td>80.2</td><td>80.9</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L1/mobilemambav2_l1_dinov3.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L1/mobilemambav2_l1_dinov3.txt">log</a></td></tr>
<tr><td>MobileMambaV2&#8209;L2‡</td><td>59.8M</td><td>81.8</td><td>82.3</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L2/mobilemambav2_l2_dinov3.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L2/mobilemambav2_l2_dinov3.txt">log</a></td></tr>
<tr><td>MobileMambaV2&#8209;L3‡</td><td>132.2M</td><td>82.9</td><td>82.9</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L3/mobilemambav2_l3_dinov3.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L3/mobilemambav2_l3_dinov3.txt">log</a></td></tr>
</tbody>
</table>

## Object Detection and Instance Segmentation on COCO 2017

### SSDLite

| Backbone | #Params | FLOPs | Resolution | AP | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B1 | 18.7M | 1.7G | 320×320 | 24.2 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-320/B1/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B1/mobilemambav2_b1_coco_ssdlite_320.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B1/mobilemambav2_b1_coco_ssdlite_320.txt) |
| MobileMambaV2-B‡ | 18.7M | 1.7G | 320×320 | 24.4 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-320/B-distilled/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_320.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_320.txt) |
| MobileMambaV2-B1 | 18.7M | 4.5G | 512×512 | 29.8 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-512/B1/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B1/mobilemambav2_b1_coco_ssdlite_512.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B1/mobilemambav2_b1_coco_ssdlite_512.txt) |
| MobileMambaV2-B‡ | 18.7M | 4.5G | 512×512 | 29.9 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-512/B-distilled/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_512.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_512.txt) |

### RetinaNet

<table width="100%">
<thead>
<tr><th width="260">Backbone</th><th width="85">AP</th><th width="85">AP50</th><th width="85">AP75</th><th width="85">APS</th><th width="85">APM</th><th width="85">APL</th><th width="90">Config</th><th width="140">Checkpoint</th><th width="70">Log</th></tr>
</thead>
<tbody>
<tr><td>MobileMambaV2&#8209;B1</td><td>39.5</td><td>59.9</td><td>42.1</td><td>21.8</td><td>43.0</td><td>53.4</td><td><a href="https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/RetinaNet/B1/config.py">config</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B1/mobilemambav2_b1_coco_retinanet.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B1/mobilemambav2_b1_coco_retinanet.txt">log</a></td></tr>
<tr><td>MobileMambaV2&#8209;B‡</td><td>39.7</td><td>59.9</td><td>42.3</td><td>21.9</td><td>42.8</td><td>54.1</td><td><a href="https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/RetinaNet/B-distilled/config.py">config</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B-distilled/mobilemambav2_b_dinov3_coco_retinanet.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B-distilled/mobilemambav2_b_dinov3_coco_retinanet.txt">log</a></td></tr>
</tbody>
</table>

### Mask R-CNN

<table width="100%">
<thead>
<tr><th width="260">Backbone</th><th width="85">Box<br>AP</th><th width="85">Box<br>AP50</th><th width="85">Box<br>AP75</th><th width="85">Mask<br>AP</th><th width="85">Mask<br>AP50</th><th width="85">Mask<br>AP75</th><th width="90">Config</th><th width="140">Checkpoint</th><th width="70">Log</th></tr>
</thead>
<tbody>
<tr><td>MobileMambaV2&#8209;B1</td><td>40.1</td><td>61.6</td><td>43.4</td><td>36.8</td><td>58.5</td><td>39.2</td><td><a href="https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/MaskRCNN/B1/config.py">config</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B1/mobilemambav2_b1_coco_maskrcnn.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B1/mobilemambav2_b1_coco_maskrcnn.txt">log</a></td></tr>
<tr><td>MobileMambaV2&#8209;B‡</td><td>40.9</td><td>62.1</td><td>44.3</td><td>37.5</td><td>59.0</td><td>40.0</td><td><a href="https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/MaskRCNN/B-distilled/config.py">config</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B-distilled/mobilemambav2_b_dinov3_coco_maskrcnn.pth">checkpoint</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B-distilled/mobilemambav2_b_dinov3_coco_maskrcnn.txt">log</a></td></tr>
</tbody>
</table>

## Semantic Segmentation on ADE20K

### DeepLabV3

| Backbone | #Params | FLOPs | Resolution | mIoU | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B4 | 23.7M | 5.3G | 512×512 | 37.0 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/DeepLabV3/B4/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B4/mobilemambav2_b4_ade20k_deeplabv3.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B4/mobilemambav2_b4_ade20k_deeplabv3.txt) |
| MobileMambaV2-B‡ | 23.7M | 5.3G | 512×512 | 37.8 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/DeepLabV3/B-distilled/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B-distilled/mobilemambav2_b_dinov3_ade20k_deeplabv3.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B-distilled/mobilemambav2_b_dinov3_ade20k_deeplabv3.txt) |

### PSPNet

| Backbone | #Params | FLOPs | Resolution | mIoU | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B4 | 21.3M | 5.1G | 512×512 | 36.9 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/PSPNet/B4/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B4/mobilemambav2_b4_ade20k_pspnet.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B4/mobilemambav2_b4_ade20k_pspnet.txt) |
| MobileMambaV2-B‡ | 21.3M | 5.1G | 512×512 | 37.5 | [config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/PSPNet/B-distilled/config.py) | [checkpoint](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B-distilled/mobilemambav2_b_dinov3_ade20k_pspnet.pth) | [log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B-distilled/mobilemambav2_b_dinov3_ade20k_pspnet.txt) |

## Robotic Manipulation on Meta-World

<table width="100%">
<thead>
<tr><th width="28%">Backbone</th><th width="10%">Bin-picking</th><th width="10%">Assembly</th><th width="10%">Button-press</th><th width="10%">Drawer-open</th><th width="10%">Hammer</th><th width="10%">Mean</th><th width="12%">Checkpoint</th></tr>
</thead>
<tbody>
<tr><td>MobileMambaV2&#8209;L1</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/bin-picking/mobilemambav2_l1_metaworld_bin_picking.txt">53.6</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/assembly/mobilemambav2_l1_metaworld_assembly.txt">98.8</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/button-press-topdown/mobilemambav2_l1_metaworld_button_press_topdown.txt">77.6</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/drawer-open/mobilemambav2_l1_metaworld_drawer_open.txt">96.0</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/hammer/mobilemambav2_l1_metaworld_hammer.txt">74.0</a></td><td>80.0</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/tree/main/weights/downstream/Meta-World/L1">checkpoint</a></td></tr>
<tr><td>MobileMambaV2&#8209;L1‡</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/bin-picking/mobilemambav2_l1_dinov3_metaworld_bin_picking.txt">61.6</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/assembly/mobilemambav2_l1_dinov3_metaworld_assembly.txt">97.6</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/button-press-topdown/mobilemambav2_l1_dinov3_metaworld_button_press_topdown.txt">88.4</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/drawer-open/mobilemambav2_l1_dinov3_metaworld_drawer_open.txt">94.0</a></td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/hammer/mobilemambav2_l1_dinov3_metaworld_hammer.txt">84.8</a></td><td>85.3</td><td><a href="https://huggingface.co/MochunniaN1/MobileMambaV2/tree/main/weights/downstream/Meta-World/L1-distilled">checkpoint</a></td></tr>
</tbody>
</table>

---

# Classification

## Environment

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -r distillation/requirements.txt -c requirements.txt
python -m pip install 'https://github.com/state-spaces/mamba/releases/download/v2.3.1/mamba_ssm-2.3.1+cu12torch2.10cxx11abiTRUE-cp310-cp310-linux_x86_64.whl'
```

## Prepare ImageNet-1K

Obtain `ILSVRC2012_img_train.tar`, `ILSVRC2012_img_val.tar` and `ILSVRC2012_devkit_t12.tar.gz` from [ImageNet](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php), then convert them to LMDB:

```sh
python data/prepare.py imagenet --archives /path/to/ilsvrc2012
```

The classification commands use this layout:

```text
data/imagenet/
  train.lmdb
  val.lmdb
```

For existing LMDBs or image folders, see [dataset preparation](https://github.com/ssj9596/MobileMambaV2/blob/main/data/README.md).

## Training

Train with 8 GPUs in one node:

```sh
torchrun --standalone --nproc_per_node=8 run.py \
    -c configs/mobilemambav2/t2.py -m train data.root=data/imagenet
```

For † models, place the TResNet-L teacher at `pretrained/tresnet_l_v2_83_9.pth`:

```sh
torchrun --standalone --nproc_per_node=8 run.py \
    -c configs/mobilemambav2/t2s.py -m train data.root=data/imagenet
```

## Evaluation

```sh
torchrun --standalone --nproc_per_node=1 run.py \
    -c configs/mobilemambav2/t2.py -m test_net data.root=data/imagenet \
    model.model_kwargs.checkpoint_path=weights/classification/T2/mobilemambav2_t2.pth
```

# DINOv3 Feature Distillation

Place the DINOv3 ViT-L/16 teacher under `pretrained/dinov3-vitl16-pretrain-lvd1689m/`.

```sh
python -m distillation.train --model L1 --data data/imagenet/train.lmdb \
    --out runs/dino-L1 --nodes 1 --devices 8 --batch-size 1024 --epochs 300
```

# Downstream Detection and Segmentation

## Installation

```sh
MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=4 python -m pip install \
    --no-build-isolation --no-binary=mmcv -r downstream/requirements.txt
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

## Object Detection

```sh
# prepare dataset
python data/prepare.py coco
# train the model
det_tools=$(python -c "import pathlib,mmdet; print(pathlib.Path(mmdet.__file__).parent/'.mim/tools')")
bash "$det_tools/dist_train.sh" configs/COCO/MaskRCNN/B1/config.py 8 --work-dir runs/maskrcnn-b1
```

## Semantic Segmentation

```sh
# prepare dataset
python data/prepare.py ade20k
# train the model
seg_tools=$(python -c "import pathlib,mmseg; print(pathlib.Path(mmseg.__file__).parent/'.mim/tools')")
bash "$seg_tools/dist_train.sh" configs/ADE20K/DeepLabV3/B4/config.py 8 --work-dir runs/deeplabv3-b4
```

# Meta-World

## Training

```sh
python data/prepare.py metaworld
task=drawer-open
encoder=l1_dino_w866
demo="data/metaworld-expert-v1.0/${task}-v2-goal-observable.pickle"
cache="runs/${encoder}/${task}/features"
policy="runs/${encoder}/${task}/policy"
python -m downstream.metaworld.prepare --model "$encoder" --data "$demo" --out-dir "$cache"
python -m downstream.metaworld.train --cache "$cache" --out-dir "$policy"
for epoch in 010 020 030 040 050 060 070 080 090 100; do
    python -m downstream.metaworld.calibrate --cache "$cache" \
        --checkpoint "$policy/epoch_${epoch}.pt" --out "$policy/calibrated/epoch_${epoch}.pt"
done
```

## Evaluation

Install [MuJoCo 2.0](https://www.roboti.us/download.html) and its [activation key](https://www.roboti.us/license.html). On Ubuntu, install `build-essential libosmesa6-dev libgl1-mesa-dev libglfw3-dev` for headless rendering.

```sh
export MUJOCO_PY_MUJOCO_PATH=/path/to/mujoco200_linux
export MUJOCO_PY_MJKEY_PATH=/path/to/mjkey.txt
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_FORCE_CPU=1
python -m pip install Cython==0.29.37 gym==0.23.1 glfw==2.7.0 fasteners==0.19 patchelf==0.17.2.2 'imageio<3' cffi
python -m pip install --no-build-isolation mujoco-py==2.0.2.13
python -m pip install --no-deps 'https://github.com/Farama-Foundation/Metaworld/archive/4e896a5de0549fbc0b57ce9e7f86d8c98ca8662b.tar.gz'
```

```sh
python -m downstream.metaworld.evaluate --task drawer-open \
    --checkpoint weights/downstream/Meta-World/L1-distilled/drawer-open/mobilemambav2_l1_dinov3_metaworld_drawer_open_epoch_100.pt \
    --seed 54321 --episodes 25 --horizon 500 --out runs/drawer-open-eval.json
```

# Acknowledgements

We thank [MobileMamba](https://github.com/lewandofskee/MobileMamba), [Mamba](https://github.com/state-spaces/mamba), [timm](https://github.com/huggingface/pytorch-image-models), [LightlyTrain](https://github.com/lightly-ai/lightly-train), [MMDetection](https://github.com/open-mmlab/mmdetection) and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) for their open-source code.

### MIT License
