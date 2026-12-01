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
| MobileMambaV2-T1 | 5.0M | 162M | 192×192 | 69.3 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t1.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1/mobilemambav2_t1.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1/mobilemambav2_t1.txt) |
| MobileMambaV2-T1† | 5.0M | 162M | 192×192 | 73.1 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t1s.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1s/mobilemambav2_t1s.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T1s/mobilemambav2_t1s.txt) |
| MobileMambaV2-T2 | 9.2M | 285M | 192×192 | 74.1 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t2.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2/mobilemambav2_t2.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2/mobilemambav2_t2.txt) |
| MobileMambaV2-T2† | 9.2M | 285M | 192×192 | 77.2 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t2s.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2s/mobilemambav2_t2s.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T2s/mobilemambav2_t2s.txt) |
| MobileMambaV2-T4 | 14.6M | 452M | 192×192 | 76.4 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t4.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4/mobilemambav2_t4.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4/mobilemambav2_t4.txt) |
| MobileMambaV2-T4† | 14.6M | 452M | 192×192 | 79.1 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/t4s.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4s/mobilemambav2_t4s.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/T4s/mobilemambav2_t4s.txt) |
| MobileMambaV2-S6 | 15.4M | 706M | 224×224 | 78.3 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/s6.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6/mobilemambav2_s6.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6/mobilemambav2_s6.txt) |
| MobileMambaV2-S6† | 15.4M | 706M | 224×224 | 80.8 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/s6s.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6s/mobilemambav2_s6s.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/S6s/mobilemambav2_s6s.txt) |
| MobileMambaV2-B1 | 17.8M | 1219M | 256×256 | 80.2 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b1.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1/mobilemambav2_b1.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1/mobilemambav2_b1.txt) |
| MobileMambaV2-B1† | 17.8M | 1219M | 256×256 | 82.4 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b1s.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1s/mobilemambav2_b1s.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B1s/mobilemambav2_b1s.txt) |
| MobileMambaV2-B2 | 17.8M | 2738M | 384×384 | 81.8 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b2.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2/mobilemambav2_b2.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2/mobilemambav2_b2.txt) |
| MobileMambaV2-B2† | 17.8M | 2738M | 384×384 | 83.3 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b2s.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2s/mobilemambav2_b2s.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B2s/mobilemambav2_b2s.txt) |
| MobileMambaV2-B4 | 17.8M | 4875M | 512×512 | 82.7 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b4.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4/mobilemambav2_b4.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4/mobilemambav2_b4.txt) |
| MobileMambaV2-B4† | 17.8M | 4875M | 512×512 | 83.7 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/b4s.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4s/mobilemambav2_b4s.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/B4s/mobilemambav2_b4s.txt) |
| MobileMambaV2-L1 | 32.2M | 4.9G | 384×384 | 82.7 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/l1.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L1/mobilemambav2_l1.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L1/mobilemambav2_l1.txt) |
| MobileMambaV2-L2 | 60.4M | 9.1G | 384×384 | 83.6 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/l2.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L2/mobilemambav2_l2.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L2/mobilemambav2_l2.txt) |
| MobileMambaV2-L3 | 132.9M | 34.2G | 512×512 | 84.3 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/mobilemambav2/l3.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L3/mobilemambav2_l3.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/classification/L3/mobilemambav2_l3.txt) |

## DINOv3 Feature Distillation

| Model | #Params | Top-1 (256×256) | Top-1 (512×512) | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B‡ | 17.4M | 78.6 | 79.2 | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/B/mobilemambav2_b_dinov3.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/B/mobilemambav2_b_dinov3.txt) |
| MobileMambaV2-L1‡ | 31.6M | 80.2 | 80.9 | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L1/mobilemambav2_l1_dinov3.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L1/mobilemambav2_l1_dinov3.txt) |
| MobileMambaV2-L2‡ | 59.8M | 81.8 | 82.3 | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L2/mobilemambav2_l2_dinov3.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L2/mobilemambav2_l2_dinov3.txt) |
| MobileMambaV2-L3‡ | 132.2M | 82.9 | 82.9 | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L3/mobilemambav2_l3_dinov3.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/distillation/L3/mobilemambav2_l3_dinov3.txt) |

## Object Detection and Instance Segmentation on COCO 2017

### SSDLite

| Backbone | #Params | FLOPs | Resolution | AP | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B1 | 18.7M | 1.7G | 320×320 | 24.2 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-320/B1/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B1/mobilemambav2_b1_coco_ssdlite_320.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B1/mobilemambav2_b1_coco_ssdlite_320.txt) |
| MobileMambaV2-B‡ | 18.7M | 1.7G | 320×320 | 24.4 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-320/B-distilled/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_320.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-320/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_320.txt) |
| MobileMambaV2-B1 | 18.7M | 4.5G | 512×512 | 29.8 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-512/B1/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B1/mobilemambav2_b1_coco_ssdlite_512.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B1/mobilemambav2_b1_coco_ssdlite_512.txt) |
| MobileMambaV2-B‡ | 18.7M | 4.5G | 512×512 | 29.9 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/SSDLite-512/B-distilled/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_512.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/SSDLite-512/B-distilled/mobilemambav2_b_dinov3_coco_ssdlite_512.txt) |

### RetinaNet

| Backbone | AP | AP50 | AP75 | APS | APM | APL | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B1 | 39.5 | 59.9 | 42.1 | 21.8 | 43.0 | 53.4 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/RetinaNet/B1/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B1/mobilemambav2_b1_coco_retinanet.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B1/mobilemambav2_b1_coco_retinanet.txt) |
| MobileMambaV2-B‡ | 39.7 | 59.9 | 42.3 | 21.9 | 42.8 | 54.1 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/RetinaNet/B-distilled/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B-distilled/mobilemambav2_b_dinov3_coco_retinanet.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/RetinaNet/B-distilled/mobilemambav2_b_dinov3_coco_retinanet.txt) |

### Mask R-CNN

| Backbone | Box AP | Box AP50 | Box AP75 | Mask AP | Mask AP50 | Mask AP75 | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B1 | 40.1 | 61.6 | 43.4 | 36.8 | 58.5 | 39.2 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/MaskRCNN/B1/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B1/mobilemambav2_b1_coco_maskrcnn.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B1/mobilemambav2_b1_coco_maskrcnn.txt) |
| MobileMambaV2-B‡ | 40.9 | 62.1 | 44.3 | 37.5 | 59.0 | 40.0 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/COCO/MaskRCNN/B-distilled/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B-distilled/mobilemambav2_b_dinov3_coco_maskrcnn.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/COCO/MaskRCNN/B-distilled/mobilemambav2_b_dinov3_coco_maskrcnn.txt) |

## Semantic Segmentation on ADE20K

### DeepLabV3

| Backbone | #Params | FLOPs | Resolution | mIoU | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B4 | 23.7M | 5.3G | 512×512 | 37.0 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/DeepLabV3/B4/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B4/mobilemambav2_b4_ade20k_deeplabv3.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B4/mobilemambav2_b4_ade20k_deeplabv3.txt) |
| MobileMambaV2-B‡ | 23.7M | 5.3G | 512×512 | 37.8 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/DeepLabV3/B-distilled/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B-distilled/mobilemambav2_b_dinov3_ade20k_deeplabv3.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/DeepLabV3/B-distilled/mobilemambav2_b_dinov3_ade20k_deeplabv3.txt) |

### PSPNet

| Backbone | #Params | FLOPs | Resolution | mIoU | Config | Checkpoint | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-B4 | 21.3M | 5.1G | 512×512 | 36.9 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/PSPNet/B4/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B4/mobilemambav2_b4_ade20k_pspnet.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B4/mobilemambav2_b4_ade20k_pspnet.txt) |
| MobileMambaV2-B‡ | 21.3M | 5.1G | 512×512 | 37.5 | [Config](https://github.com/ssj9596/MobileMambaV2/blob/main/configs/ADE20K/PSPNet/B-distilled/config.py) | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B-distilled/mobilemambav2_b_dinov3_ade20k_pspnet.pth) | [Log](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/ADE20K/PSPNet/B-distilled/mobilemambav2_b_dinov3_ade20k_pspnet.txt) |

## Robotic Manipulation on Meta-World

| Backbone | Bin-picking | Assembly | Button-press | Drawer-open | Hammer | Mean | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileMambaV2-L1 | [53.6](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/bin-picking/mobilemambav2_l1_metaworld_bin_picking.txt) | [98.8](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/assembly/mobilemambav2_l1_metaworld_assembly.txt) | [77.6](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/button-press-topdown/mobilemambav2_l1_metaworld_button_press_topdown.txt) | [96.0](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/drawer-open/mobilemambav2_l1_metaworld_drawer_open.txt) | [74.0](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1/hammer/mobilemambav2_l1_metaworld_hammer.txt) | 80.0 | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/tree/main/weights/downstream/Meta-World/L1) |
| MobileMambaV2-L1‡ | [61.6](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/bin-picking/mobilemambav2_l1_dinov3_metaworld_bin_picking.txt) | [97.6](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/assembly/mobilemambav2_l1_dinov3_metaworld_assembly.txt) | [88.4](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/button-press-topdown/mobilemambav2_l1_dinov3_metaworld_button_press_topdown.txt) | [94.0](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/drawer-open/mobilemambav2_l1_dinov3_metaworld_drawer_open.txt) | [84.8](https://huggingface.co/MochunniaN1/MobileMambaV2/blob/main/weights/downstream/Meta-World/L1-distilled/hammer/mobilemambav2_l1_dinov3_metaworld_hammer.txt) | 85.3 | [HF](https://huggingface.co/MochunniaN1/MobileMambaV2/tree/main/weights/downstream/Meta-World/L1-distilled) |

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
