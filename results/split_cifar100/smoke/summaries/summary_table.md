| Method | Final ACC (%) | Forgetting (pp) | Resident arrays (bytes) | Replay buffer |
| --- | ---: | ---: | ---: | ---: |
| Naive MLP | 2.40 (n=1) | 25.28 (n=1) | 3,249,552 | - |
| Replay-300 (Research) | 4.76 (n=1) | 26.33 (n=1) | 4,171,468 | 300 rows / 921,916 B |
| Replay-64KiB | 3.57 (n=1) | 30.41 (n=1) | 3,314,101 | 21 rows / 64,549 B |
| EWC | 2.66 (n=1) | 22.97 (n=1) | 61,741,488 | - |
| DER++-300 | 3.63 (n=1) | 26.23 (n=1) | 4,291,468 | 300 rows / 1,041,916 B |
| MNEMA | 1.03 (n=1) | 5.20 (n=1) | 36,832,860 | FastStore <= 319 rows / 66,352 B peak |
