# AIHWKIT vs NumPy model (relative MVM error, mean of 3 seeds, 128 random inputs)

AIHWKIT: InferenceRPUConfig + PCMLikeNoiseModel(g_max=25), out_noise 0.01, default drift compensation.
NumPy: 4 bit, prog 0.02, read 0.01, 300 K, with global drift compensation. The two are not calibrated to each other.

| size | t (s) | AIHWKIT | NumPy (drift-comp) |
|---|---|---|---|
| 16x16 | 1 | 0.1028 | 0.0850 |
| 16x16 | 3600 | 0.1277 | 0.0850 |
| 16x16 | 86400 | 0.1394 | 0.0850 |
| 16x16 | 31536000 | 0.1703 | 0.0850 |
| 32x32 | 1 | 0.1210 | 0.1049 |
| 32x32 | 3600 | 0.1369 | 0.1049 |
| 32x32 | 86400 | 0.1465 | 0.1049 |
| 32x32 | 31536000 | 0.1964 | 0.1049 |
| 64x64 | 1 | 0.1209 | 0.1053 |
| 64x64 | 3600 | 0.1375 | 0.1053 |
| 64x64 | 86400 | 0.1528 | 0.1053 |
| 64x64 | 31536000 | 0.1972 | 0.1053 |
| 128x128 | 1 | 0.1316 | 0.1207 |
| 128x128 | 3600 | 0.1496 | 0.1207 |
| 128x128 | 86400 | 0.1662 | 0.1207 |
| 128x128 | 31536000 | 0.2131 | 0.1207 |
| 256x256 | 1 | 0.1366 | 0.1261 |
| 256x256 | 3600 | 0.1531 | 0.1261 |
| 256x256 | 86400 | 0.1707 | 0.1261 |
| 256x256 | 31536000 | 0.2181 | 0.1261 |
