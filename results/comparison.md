| Model | Description | Parameters | Training time (min) | Test accuracy | Test macro F1 | Forward pass (images/s) |
|---|---|---|---|---|---|---|
| resnet18 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 12.6 | 0.9967 | 0.9967 | 2789 |
| resnet18_bs128 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 12.5 | 0.9952 | 0.9952 | 2794 |
| resnet18_bs32 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 11.9 | 0.9952 | 0.9951 | 2707 |
| resnet18_lr1e-3 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 12.1 | 0.9946 | 0.9946 | 2733 |
| resnet18_lr1e-5 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 11.7 | 0.9802 | 0.9799 | 2842 |
| scratch_cnn | Scratch CNN (baseline, lr=1e-3, bs=64) | 395,064 | 11.7 | 0.9102 | 0.9098 | n/a |
| scratch_cnn_bs128 | Scratch CNN (lr=1e-3, bs=128) | 395,064 | 21.2 | 0.8758 | 0.8747 | n/a |
| scratch_cnn_bs32 | Scratch CNN (lr=1e-3, bs=32) | 395,064 | 12.0 | 0.9206 | 0.9201 | n/a |
| scratch_cnn_lr0.0001 | Scratch CNN (lr=0.0001, bs=64) | 395,064 | 11.3 | 0.6063 | 0.5902 | n/a |
| scratch_cnn_lr1e-05 | Scratch CNN (lr=1e-05, bs=64) | 395,064 | 11.8 | 0.2075 | 0.1702 | n/a |
