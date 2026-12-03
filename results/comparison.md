| Model | Description | Parameters | Training time (min) | Test accuracy | Test macro F1 | Forward pass (images/s) | test_official accuracy |
|---|---|---|---|---|---|---|---|
| resnet18 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 12.6 | 0.9967 | 0.9967 | 2856 | 1.0000 |
| resnet18_bs128 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 12.5 | 0.9952 | 0.9952 | 2794 | 1.0000 |
| resnet18_bs32 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 11.9 | 0.9952 | 0.9951 | 2707 | 1.0000 |
| resnet18_lr1e-3 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 12.1 | 0.9946 | 0.9946 | 2733 | 1.0000 |
| resnet18_lr1e-5 | ResNet-18, ImageNet-pretrained, fine-tuned | 11,188,824 | 11.7 | 0.9802 | 0.9799 | 2842 | 1.0000 |
| scratch_cnn | Scratch CNN (baseline, lr=1e-3, bs=64) | 395,064 | 5.2 | 0.9431 | 0.9427 | n/a | n/a |
| scratch_cnn_bs128 | Scratch CNN (lr=1e-3, bs=128) | 395,064 | 5.8 | 0.9274 | 0.9266 | n/a | n/a |
| scratch_cnn_bs32 | Scratch CNN (lr=1e-3, bs=32) | 395,064 | 6.1 | 0.9357 | 0.9350 | n/a | n/a |
| scratch_cnn_lr0.0001 | Scratch CNN (lr=0.0001, bs=64) | 395,064 | 4.9 | 0.7687 | 0.7596 | n/a | n/a |
| scratch_cnn_lr1e-05 | Scratch CNN (lr=1e-05, bs=64) | 395,064 | 4.8 | 0.2916 | 0.2638 | n/a | n/a |
