# Sweep summary (NumPy backend, mean of 3 seeds, 128 random input vectors)

Backend: NumPy model (not AIHWKIT). Error = ||y - y_ideal|| / ||y_ideal||. Full grid in sweep.csv.

## Error vs array size (bits=4, prog=0.02, read=0.05, T=300K, t=1s)

| size | rel err |
|---|---|
| 16x16 | 0.0982 |
| 32x32 | 0.1155 |
| 64x64 | 0.1156 |
| 128x128 | 0.1298 |
| 256x256 | 0.1350 |

## Error vs conductance bits (64x64, prog=0.0, read=0.01, T=300K, t=1s)

| bits | rel err |
|---|---|
| analog | 0.0100 |
| 2 | 0.3278 |
| 3 | 0.1417 |
| 4 | 0.0669 |
| 6 | 0.0184 |

## Drift, raw vs compensated (64x64, bits=4, prog=0.02, read=0.01, T=300K)

| t (s) | raw | drift-comp |
|---|---|---|
| 1 | 0.1053 | 0.1054 |
| 3600 | 0.3578 | 0.1054 |
| 31536000 | 0.5895 | 0.1054 |

## Read noise vs temperature (64x64, bits=6, prog=0.0, read=0.05, t=1s)

| T (K) | rel err |
|---|---|
| 4 | 0.0165 |
| 77 | 0.0296 |
| 300 | 0.0521 |
