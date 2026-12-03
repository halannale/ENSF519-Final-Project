| Run | Batch size | Fine-tune lr | Best epoch | Val accuracy | Val loss | Test accuracy | Training (min) |
|---|---|---|---|---|---|---|---|
| lr1e-3 | 64 | 0.001 | 4 | 0.9977 | 0.0071 | 0.9946 | 12.1 |
| bs32 | 32 | 0.0001 | 7 | 0.9970 | 0.0068 | 0.9952 | 11.9 |
| baseline | 64 | 0.0001 | 6 | 0.9967 | 0.0099 | 0.9967 | 12.6 |
| bs128 | 128 | 0.0001 | 7 | 0.9965 | 0.0108 | 0.9952 | 12.5 |
| lr1e-5 | 64 | 1e-05 | 7 | 0.9845 | 0.0467 | 0.9802 | 11.7 |

Best by validation accuracy: **lr1e-3**.
