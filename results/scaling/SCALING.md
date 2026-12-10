# Projection quality vs N — jinaclip-512-1m

36 threads · seeds [0, 1, 2] · mean ± sd over seeds. **combined** = mean of local and global after min-max scaling each across the methods at that N (relative: compare within one N only). Local scores use 10,000 anchor points above N = 100,000, every point otherwise. Orphans and stranded always use every point.

**orphans** = share of points none of whose 5 nearest map neighbours is among their 15 true neighbours; **stranded** = share of points in a group of at most 4 that has no such link to the rest of the map. Lower is better. Neither is part of local or combined; lance optimises against both directly.

![Projection quality](figures/jinaclip-512-1m-quality-map.png)

## N = 10,000

| algorithm | combined | local (trust.) | global (pair ρ) | triplet | orphans | stranded | fit s | peak RAM GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ncvis-plus-rinnd-default | 0.93 | 0.9232 ± 0.0007 | 0.330 ± 0.002 | 0.604 ± 0.000 | 14.34% ± 0.27% | 15.74% ± 0.50% | 2.0 | 0.2 |
| anchormap | 0.88 | 0.8574 ± 0.0020 | 0.369 ± 0.004 | 0.615 ± 0.002 | 13.28% ± 0.26% | 24.66% ± 0.13% | 26.5 | 0.7 |
| mrs-dreams-fft-rinnd-default | 0.74 | 0.9008 ± 0.0013 | 0.244 ± 0.021 | 0.586 ± 0.004 | 12.33% ± 0.67% | 19.48% ± 1.20% | 2.2 | 0.5 |
| lance | 0.73 | 0.9165 ± 0.0014 | 0.221 ± 0.004 | 0.577 ± 0.001 | 4.82% ± 0.18% | 6.46% ± 0.53% | 5.6 | 0.1 |
| opentsne-fft-rinnd-default | 0.67 | 0.9070 ± 0.0020 | 0.198 ± 0.021 | 0.568 ± 0.004 | 6.12% ± 0.19% | 11.26% ± 0.34% | 35.0 | 0.7 |
| mrs-tsne-fft-rinnd-default | 0.67 | 0.9117 ± 0.0011 | 0.192 ± 0.027 | 0.570 ± 0.005 | 7.89% ± 0.03% | 13.16% ± 0.28% | 2.4 | 0.6 |
| ncvis-rinnd-default | 0.52 | 0.8965 ± 0.0018 | 0.126 ± 0.021 | 0.552 ± 0.005 | 33.38% ± 0.63% | 37.16% ± 1.32% | 0.5 | 0.2 |
| umap-learn-rinnd-default | 0.44 | 0.8522 ± 0.0031 | 0.122 ± 0.014 | 0.554 ± 0.003 | 42.82% ± 0.21% | 54.66% ± 0.45% | 1.8 | 0.5 |
| mrs-umap-rinnd-default | 0.36 | 0.8160 ± 0.0041 | 0.115 ± 0.006 | 0.550 ± 0.003 | 50.26% ± 0.68% | 64.97% ± 0.47% | 0.5 | 0.1 |
| pca | 0.34 | 0.6443 ± 0.0000 | 0.278 ± 0.000 | 0.601 ± 0.000 | 94.99% ± 0.00% | 98.80% ± 0.00% | 0.1 | 0.2 |
| mrs-pacmap-rinnd-default | 0.30 | 0.8122 ± 0.0023 | 0.087 ± 0.009 | 0.549 ± 0.002 | 59.71% ± 0.42% | 73.81% ± 0.87% | 3.5 | 0.5 |

## N = 100,000

| algorithm | combined | local (trust.) | global (pair ρ) | triplet | orphans | stranded | fit s | peak RAM GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ncvis-plus-rinnd-default | 1.00 | 0.9626 ± 0.0002 | 0.326 ± 0.004 | 0.601 ± 0.001 | 26.72% ± 0.17% | 31.30% ± 0.53% | 6.1 | 0.5 |
| anchormap | 0.93 | 0.9288 ± 0.0018 | 0.320 ± 0.006 | 0.605 ± 0.002 | 17.21% ± 0.14% | 29.18% ± 0.35% | 45.1 | 2.5 |
| lance | 0.89 | 0.9488 ± 0.0018 | 0.285 ± 0.017 | 0.593 ± 0.004 | 8.67% ± 1.03% | 11.97% ± 1.37% | 11.2 | 0.4 |
| mrs-tsne-fft-rinnd-default | 0.76 | 0.9572 ± 0.0006 | 0.214 ± 0.014 | 0.578 ± 0.004 | 15.54% ± 0.33% | 24.97% ± 0.57% | 15.4 | 1.6 |
| opentsne-fft-rinnd-default | 0.73 | 0.9582 ± 0.0002 | 0.202 ± 0.005 | 0.574 ± 0.002 | 9.77% ± 0.07% | 17.58% ± 0.08% | 82.9 | 1.6 |
| mrs-dreams-fft-rinnd-default | 0.66 | 0.9352 ± 0.0010 | 0.184 ± 0.013 | 0.570 ± 0.006 | 32.59% ± 2.59% | 49.77% ± 3.37% | 15.6 | 1.5 |
| ncvis-rinnd-default | 0.48 | 0.9222 ± 0.0007 | 0.109 ± 0.022 | 0.546 ± 0.005 | 58.55% ± 0.31% | 69.99% ± 0.36% | 4.4 | 0.4 |
| umap-learn-rinnd-default | 0.45 | 0.8816 ± 0.0003 | 0.121 ± 0.009 | 0.551 ± 0.001 | 66.66% ± 0.25% | 80.65% ± 0.26% | 7.3 | 0.8 |
| mrs-umap-rinnd-default | 0.38 | 0.8525 ± 0.0010 | 0.113 ± 0.015 | 0.549 ± 0.004 | 69.50% ± 0.41% | 83.79% ± 0.38% | 3.3 | 0.4 |
| pca | 0.33 | 0.6442 ± 0.0000 | 0.243 ± 0.000 | 0.597 ± 0.000 | 97.27% ± 0.00% | 99.44% ± 0.00% | 0.4 | 0.5 |
| mrs-pacmap-rinnd-default | 0.30 | 0.8330 ± 0.0002 | 0.086 ± 0.003 | 0.547 ± 0.001 | 78.99% ± 0.26% | 89.92% ± 0.21% | 24.6 | 2.2 |

## N = 512,000

| algorithm | combined | local (trust.) | global (pair ρ) | triplet | orphans | stranded | fit s | peak RAM GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ncvis-plus-rinnd-default | 1.00 | 0.9735 ± 0.0003 | 0.338 ± 0.007 | 0.602 ± 0.002 | 42.45% ± 0.19% | 52.58% ± 0.25% | 25.3 | 2.0 |
| anchormap | 0.86 | 0.9408 ± 0.0010 | 0.290 ± 0.005 | 0.597 ± 0.002 | 29.48% ± 0.15% | 47.73% ± 0.15% | 145.6 | 9.0 |
| mrs-tsne-fft-rinnd-default | 0.72 | 0.9683 ± 0.0006 | 0.188 ± 0.018 | 0.569 ± 0.005 | 28.85% ± 0.06% | 45.74% ± 0.17% | 73.2 | 5.6 |
| opentsne-fft-rinnd-default | 0.68 | 0.9705 ± 0.0002 | 0.168 ± 0.003 | 0.564 ± 0.001 | 21.62% ± 0.03% | 36.44% ± 0.06% | 241.8 | 4.2 |
| mrs-dreams-fft-rinnd-default | 0.65 | 0.9394 ± 0.0015 | 0.176 ± 0.008 | 0.568 ± 0.003 | 46.86% ± 2.31% | 68.54% ± 2.42% | 74.9 | 5.4 |
| lance | 0.58 | 0.9354 ± 0.0027 | 0.141 ± 0.061 | 0.545 ± 0.018 | 38.17% ± 0.09% | 47.22% ± 0.14% | 40.1 | 1.7 |
| umap-learn-rinnd-default | 0.46 | 0.8887 ± 0.0021 | 0.114 ± 0.010 | 0.549 ± 0.003 | 75.52% ± 0.28% | 87.81% ± 0.16% | 43.3 | 2.3 |
| ncvis-rinnd-default | 0.43 | 0.9275 ± 0.0010 | 0.067 ± 0.009 | 0.531 ± 0.002 | 70.28% ± 0.21% | 82.15% ± 0.18% | 22.7 | 1.8 |
| mrs-umap-rinnd-default | 0.37 | 0.8548 ± 0.0006 | 0.093 ± 0.011 | 0.544 ± 0.004 | 76.88% ± 0.10% | 89.00% ± 0.11% | 18.0 | 1.8 |
| mrs-pacmap-rinnd-default | 0.35 | 0.8435 ± 0.0007 | 0.092 ± 0.001 | 0.545 ± 0.000 | 85.66% ± 0.07% | 93.94% ± 0.06% | 120.0 | 8.6 |
| pca | 0.31 | 0.6443 ± 0.0000 | 0.234 ± 0.000 | 0.595 ± 0.000 | 95.97% ± 0.00% | 98.62% ± 0.00% | 1.4 | 1.7 |
