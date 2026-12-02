| Run | Batch size | Fine-tune lr | Best epoch | Val accuracy | Val loss | Test accuracy | Training (min) |
|---|---|---|---|---|---|---|---|
| lr1e-3 | 64 | 0.001 | 7 | 0.9966 | 0.0108 | 0.9958 | 13.3 |
| bs32 | 32 | 0.0001 | 6 | 0.9953 | 0.0117 | 0.9955 | 13.3 |
| baseline | 64 | 0.0001 | 6 | 0.9948 | 0.0155 | 0.9944 | 19.0 |
| bs128 | 128 | 0.0001 | 4 | 0.9926 | 0.0195 | 0.9893 | 13.1 |
| lr1e-5 | 64 | 1e-05 | 7 | 0.9867 | 0.0436 | 0.9803 | 13.3 |

Best by validation accuracy: **lr1e-3**.
