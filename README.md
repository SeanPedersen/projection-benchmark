# drbench: dimensionality reduction benchmark

Which implementation gives the best 2D projection for the compute it costs? Every method runs end to
end on raw vectors with the same thread budget, and each run is scored on:

- **Local structure:** mean trustworthiness at k = 5, 15, 30. Continuity and kNN recall@15 are reported too.
- **Global structure:** Spearman ρ between original and 2D distances over 1M random point pairs.
  Triplet accuracy (1M random triplets: is j closer to i than l in both spaces?) is reported too.
  Sampling noise of both is ≤ 0.001, below the spread across seeds.
- **Misplaced points:** *orphans* are points none of whose 5 nearest map neighbours is among their 15 true
  neighbours; *stranded* points sit in a group of at most 4 with no such link to the rest of the map.
  Both are shares of all points, lower is better, and neither enters the local or combined score.
- **Cost:** fit time and peak RSS.

## Results: projection quality vs N

Eleven methods on `jinaclip-512-1m` subsampled to N = 10k, 100k and 512k; 3 seeds, 36 threads
(i9-7980XE). Methods that accept a precomputed kNN graph get a shared [RINND](https://pypi.org/project/rinnd/)
graph (default parameters); AnchorMap and lance build their own. Tables per N:
[`results/scaling/SCALING.md`](results/scaling/SCALING.md).

![Projection quality: local vs global per N](results/scaling/figures/jinaclip-512-1m-quality-map.png)

| method | combined 10k / 100k / 512k | local | global | orphans | stranded | fit time | peak RAM |
|---|---|---|---|---|---|---|---|
| [ncvis-plus](https://github.com/SeanPedersen/ncvis-plus) | **0.91** / **1.00** / **1.00** | **0.9799** | **0.336** | **9.5%** | **9.3%** | 31.5 s | 2.1 GB |
| [anchormap](https://github.com/jacobgil/anchormap) | 0.88 / 0.93 / 0.86 | 0.9408 | 0.290 | 29.5% | 47.7% | 146 s | 9.0 GB |
| mrs-tsne-fft | 0.67 / 0.76 / 0.71 | 0.9683 | 0.188 | 28.9% | 45.7% | 73 s | 5.6 GB |
| opentsne-fft | 0.67 / 0.73 / 0.67 | 0.9705 | 0.168 | 21.6% | 36.4% | 242 s | 4.2 GB |
| mrs-dreams-fft | 0.74 / 0.66 / 0.64 | 0.9394 | 0.176 | 46.9% | 68.5% | 75 s | 5.4 GB |
| lance | 0.73 / 0.89 / 0.57 | 0.9354 | 0.141 | 38.2% | 47.2% | 40 s | 1.7 GB |
| umap-learn | 0.44 / 0.44 / 0.45 | 0.8887 | 0.114 | 75.5% | 87.8% | 43 s | 2.3 GB |
| ncvis | 0.52 / 0.48 / 0.42 | 0.9275 | 0.067 | 70.3% | 82.2% | 23 s | 1.8 GB |
| mrs-umap | 0.36 / 0.38 / 0.36 | 0.8548 | 0.093 | 76.9% | 89.0% | 18 s | 1.8 GB |
| pca | 0.34 / 0.33 / 0.31 | 0.6443 | 0.234 | 96.0% | 98.6% | 1.4 s | 1.7 GB |
| mrs-pacmap | 0.30 / 0.29 / 0.34 | 0.8435 | 0.092 | 85.7% | 93.9% | 120 s | 8.6 GB |

All columns after *combined* are at N = 512k. **combined** is the mean of local and global, each
min-max scaled across these methods at that N, so it ranks methods within one N only.
Seed sd ≤ 0.004 local and ≤ 0.027 global, except lance at 512k (global 0.141 ± 0.061).

- NCVis+ (global term after AnchorMap and an orphan repair after the layout, ncvis-plus afcafe1)
  ranks first on combined at every N: the best local score at every N and the best global score
  at 100k and 512k (ρ 0.33–0.34 against 0.19–0.21 for t-SNE), at under half of manifolds-rs
  t-SNE's time and a third of its memory. It also leaves the fewest orphans and stranded points at
  every N (10k 2.2% / 0.7%, 100k 4.1% / 2.2%, 512k 9.5% / 9.3%); up to 200k its repair judges
  points by the lists of a second, wider kNN search.
- AnchorMap keeps the most global structure at 10k (ρ 0.37) and is second at 100k and 512k. Its
  local score is 0.03 below t-SNE and NCVis+ at 100k and 512k, and 0.05–0.07 below at 10k. It is
  slow at small N (26 s at 10k, where all but openTSNE take under 6 s) and needs the most memory
  at 512k.
- Among the others, openTSNE leaves the fewest misplaced points at 512k. manifolds-rs t-SNE is 0.002 lower locally,
  keeps more global structure and takes 30% of openTSNE's time, but leaves a third more orphans.
- lance (an older build than the one NCVis+'s repair was modelled on) leaves the fewest orphans
  after NCVis+ at 10k and 100k (it optimises against them), but its global score at 512k varies
  widely across seeds.
- DREAMS (t-SNE pulled towards PCA) ranks above plain t-SNE only at 10k, trading local for global structure.
- The UMAPs, PaCMAP and stock NCVis are below t-SNE on both axes at every N.

Caveats:
- Hartmut carried background load during the AnchorMap and current NCVis+ runs (one core busy with a
  foreign process): a control run of mrs-tsne-fft at 100k
  took 18–19 s against 15.4 s in the original sweep, so AnchorMap's times are up to ~20% high.
- AnchorMap runs its CPU engine with its own defaults, kNN included. Its 0.1.0 release crashes when faiss
  HNSW returns incomplete neighbour lists; the adapter recomputes those rows exactly (a few hundred
  of 100k points).
- kNN graph sizes differ: k = 15 (UMAP, NCVis, NCVis+), 60 (PaCMAP), 90 (t-SNE, DREAMS, AnchorMap).
  Graph build time and memory are charged to every run that uses the graph.
- NCVis+ uses its own defaults (`min_dist` 0.001); the other UMAP-like methods use the shared 0.1.
- Trustworthiness depends on N, so compare methods within one N. At 512k it is estimated on 10k fixed
  anchor points (ranks exact over all N). Orphans and stranded always use every point.
- openTSNE's learning rate is N / exaggeration per phase, manifolds-rs uses max(N/12, 200); both run
  750 iterations, like AnchorMap (250 early + 500 main).

### t-SNE repulsion: Barnes-Hut, qd, FFT

manifolds-rs t-SNE with three repulsion approximations, each with its own IVF kNN or the shared RINND
graph (k = 90). `dbpedia-512-100k`, 3 seeds, 36 threads, 750 iterations; fit time includes the
graph build. Full table: [`results/tsne-approx/REPORT.md`](results/tsne-approx/REPORT.md).

| method | local | global | orphans | stranded | fit time | peak RAM |
|---|---|---|---|---|---|---|
| mrs-tsne-bh | **0.9856** | 0.269 | 7.4% | 16.1% | 44 s | 1.1 GB |
| mrs-tsne-fft | 0.9851 | 0.271 | 9.4% | 19.5% | 24 s | 1.2 GB |
| mrs-tsne-bh-rinnd-default | 0.9826 | **0.291** | **6.6%** | **15.2%** | 33 s | 1.3 GB |
| mrs-tsne-fft-rinnd-default | 0.9823 | 0.284 | 8.3% | 17.9% | 21 s | 1.4 GB |
| mrs-tsne-qd-rinnd-default | 0.9786 | 0.286 | 16.8% | 31.2% | 17 s | 1.4 GB |

- Barnes-Hut on the RINND graph keeps the most global structure and leaves the fewest misplaced
  points, with the same local score as FFT on that graph, at 1.5× FFT's time.
- qd (qdtsne's depth-capped Barnes-Hut) is no faster than FFT on the same graph, is 0.003–0.004 worse
  locally and leaves twice as many orphans.
- With manifolds-rs's own kNN, local scores are higher and global lower than with the RINND graph.

Older results on `dbpedia-512-100k` (library defaults, epoch-budget curves, kNN backends; scored before
the orphans and stranded metrics existed): [`results/REPORT.md`](results/REPORT.md),
[`results/curves/CURVES.md`](results/curves/CURVES.md) and [#1](../../issues/1).

## Quick start

```sh
uv sync                     # Python 3.12; builds the vendored ncvis (needs gcc + OpenMP)
uv run pytest
uv run drbench all          # prep → run → evaluate → report, as configured in benchmark.toml
uv run drbench all --subsample 10000 --seeds 0 --results-dir results-smoke   # smoke run
uv run drbench curves       # quality vs time over a grid of epoch budgets
uv run drbench scaling --datasets jinaclip-512-1m@10000,jinaclip-512-1m@100000 --algos ...  # SCALING.md
```

Results go to `results/` (`runs.jsonl`, `metrics.jsonl`, `summary.csv`, `REPORT.md`, `figures/`).
Every step resumes: finished runs and evaluations are skipped; `--retry-failed` reruns failures and timeouts.

## Datasets

- `jinaclip-512-1m`: 999,500 × 512, L2-normalised; a local file on the benchmark host, most likely
  jina-clip-v2 caption embeddings (provenance unconfirmed; `DRBENCH_JINACLIP_1M` sets the path).
  `@100000` ⊂ `@512000`, but `@10000` is an independent draw.
- `dbpedia-512-100k`: 100k DBpedia entities embedded with OpenAI `text-embedding-3-small` (512-d),
  from [Qdrant on the HF Hub](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-small-512-100K), L2-normalised.

`name@N` selects a fixed random subsample.

## Algorithms

| name | library | language |
|---|---|---|
| `pca` | scikit-learn | Python |
| `opentsne-fft` | openTSNE | Python / C++ |
| `mrs-tsne-bh`, `mrs-tsne-fft`, `mrs-tsne-qd` (qdtsne's depth-capped Barnes-Hut; RINND variants only) | manifolds-rs | Rust |
| `mrs-dreams-fft-rinnd-default`, `mrs-dreams-bh-rinnd-default`: DREAMS, t-SNE pulled towards the PCA layout | manifolds-rs | Rust |
| `anchormap`: [AnchorMap](https://github.com/jacobgil/anchormap), FFT t-SNE with global terms that fade out at the end (CPU engine) | anchormap | Python / C++ |
| `umap-learn` (0.6 pipeline), `umap-learn-legacy` (0.5 pipeline) | umap-learn | Python / numba |
| `mrs-umap`, `mrs-pacmap` | manifolds-rs | Rust |
| `ncvis`; `ncvis-ef64` (HNSW query ef 64, recall@15 ≈ 0.94 vs 0.85); `ncvis-hq` (M 16, efC 200, ef 64, recall@15 ≈ 0.99) | ncvis (patched) | C++ |
| `ncvis-plus`, `-rinnd-default`, `-n20-rinnd-default` (20 negatives per edge): [NCVis+](https://github.com/SeanPedersen/ncvis-plus), NCVis with PCA init, retuned defaults, a faster kernel, a global term after AnchorMap's and a local-noise final phase | ncvis-plus | C++ |
| `lance` | lance-projector (closed source) | C++ |
| kNN-backend variants: `umap-learn-rinnd`, `opentsne-fft-nndescent` / `-exact`, `mrs-tsne-fft-nndescent` / `-hnsw` | as above | |
| `-rinnd-default` / `-rinnd-fast` variants of `opentsne-fft`, `mrs-tsne-fft`, `mrs-tsne-bh`, `mrs-tsne-qd`, `umap-learn`, `mrs-umap`, `mrs-pacmap`, `ncvis`: shared RINND graph, default or tuned-fast schedule | as above + RINND (Rust) | |

Shared hyperparameters: perplexity 30, n_neighbors 15, min_dist 0.1. Everything else stays at
library defaults, except where noted above.

`drbench all` runs every library at its defaults. `drbench curves` reruns each tunable algorithm with
its default epochs scaled by ×⅛ to ×2 (×4 if it still improves), with early-exaggeration and init
phases scaled along, and plots quality against wall and CPU time, since epochs aren't comparable across
algorithms.

## Measurement protocol

- **Isolation:** every (dataset, algorithm, seed) runs in a fresh worker process with the same thread
  count (`OMP/OPENBLAS/MKL/NUMBA/RAYON_NUM_THREADS`) and CPU affinity. Timed runs never overlap.
- **Warm-up:** an untimed run on 5,000 rows first, so numba JIT is not timed. It must exceed 4,096 rows:
  below that umap-learn uses exact distances and never compiles its PyNNDescent path.
- **Time:** wall clock of `fit_transform`, kNN search included, data loading excluded. CPU time is
  recorded too.
- **Shared kNN graphs:** one RINND graph per (dataset, k), reused across algorithms and seeds. A run that
  loads one is charged its build time and extra peak memory, as if it had built it. Build CPU time is
  not charged.
- **Peak memory:** the kernel's VmHWM, reset after warm-up (not `ru_maxrss`, which inherits the
  parent's RSS across fork).
- **Evaluation:** a separate step with exact ranks (chunked BLAS distances and a numba counting kernel,
  no N×N matrix). Scores carry a metrics version; `drbench evaluate` rescores stored embeddings when a
  definition changes.

## TODO

- Datasets: FMNIST, image and audio embedding sets.
- Higher target dimensions (32, 128), scored by recall.
- Rerun `results/` and `results/curves/` to score them with orphans and stranded (their embeddings are gone).
- AnchorMap's GPU engine.
- Algorithms: umap-rs (needs a Rust CLI, no Python bindings), fast-umap (GPU), TriMap, VAE, SOM, (F)LAS,
  SAUCIE, SQuaD-MDS, IsoMap, DiRe-JAX.

## Similar projects

- [dr-fidelity-benchmark](https://github.com/toorpia/dr-fidelity-benchmark)
- [dim_reduction_arena](https://github.com/Dima806/dim_reduction_arena)
