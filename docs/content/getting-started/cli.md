---
title: Command Line Interface (CLI)
weight: 2
---

# Command Line Interface (CLI)

DTW-C++ provides a full-featured CLI tool for time series clustering. After compiling the software using the [installation instructions](installation.md), run the `bin/dtwc_cl` executable.

## Features

- **Multiple clustering methods**: FastPAM, OneBatchPAM, FastCLARA, Lloyd's k-medoids, MIP, LR-core, hierarchical, and TADPole
- **DTW variants**: Standard, DDTW, WDTW, ADTW, Soft-DTW, MSM, and TWE
- **Distance metrics**: L1 (default), Euclidean and squared Euclidean
- **GPU acceleration**: the distance matrix on CUDA (NVIDIA) or Metal (macOS), with `--device gpu`
- **Configuration files**: TOML or YAML; `--print-config` writes the settings as a file `--config` reads
- **Checkpointing**: Save and resume distance matrix computation
- **Flexible I/O**: CSV/TSV and Arrow IPC input, Parquet input in a build with Arrow, configurable row/column skipping, and stable CSV outputs

## Quick Start

```bash
# Basic clustering with 5 clusters
dtwc_cl -i data.csv -k 5

# Use a TOML or YAML configuration file
dtwc_cl --config config.toml
dtwc_cl --config config.yaml

# Matrix-free FastCLARA on a large dataset
dtwc_cl -i data.csv -k 10 --method clara --device cpu -v

# Write the settings to a file, and run that file later (flags still beat it)
dtwc_cl -i data.csv -k 10 --method clara --print-config > job.toml
dtwc_cl --config job.toml
```

`dtwc_cl` reads its flags and any `--config` file into one `dtwc::Config` and runs
it with `dtwc::run`, the pipeline the C++ Tier-1 `dtwc::cluster` also runs, so the
two agree on every default, check and method choice.

## Command Reference

### Core Options

| Flag | Description | Default |
|------|-------------|---------|
| `-h, --help` | Print the live command reference | — |
| `--version` | Print the version from the repository `VERSION` source of truth | — |
| `-i, --input <path>` | Input file or folder. CSV/TSV and Arrow IPC/Feather are core; Parquet requires an Arrow-enabled build | — |
| `-o, --output <path>` | Output directory (`""` writes no file) | `./results` |
| `--name <string>` | Problem name (used in output filenames) | the input's file or folder name |
| `-k, --n-clusters <int>` | Number of clusters (required) | — |
| `-v, --verbose` | Verbose output. Its header gives the settings and the machine: host, OS, CPU and its cores, the SIMD extensions of the CPU and of the build, RAM, a GPU run's GPU, the compiler and the core library's optional libraries (`dtwc_core`'s: OpenMP, llfio, cpuinfo, HiGHS, Gurobi, CUDA, Metal; the run report adds Arrow and YAML where `dtwc_cl` has them); a fact the build or the system cannot tell reads `unknown` (the CPU's without cpuinfo, `-DDTWC_ENABLE_CPUINFO=OFF`; the RAM's without llfio) | off |
| `--no-report` | Write no run report (`<name>_report.txt`, below) and print no `Report:` line | off (a report is written) |
| `--column <name>` | The Parquet scalar/list Float32 or Float64 column to read. If omitted, the first eligible top-level column decides: a list or several scalar columns are one series per row, the only scalar column one series ([Supported data](../supported-data/)) | — |
| `--dtype <string>` | The precision the series are stored in: `float32` halves their memory, each value read as a double and rounded, with no double copy held. Flag aliases: `--data-precision`, `--data-type`; value aliases include `f32`, `fp32`, `float`, `f64`, `fp64`, `double` | `float64` |
| `--matrix-dtype <string>` | The distance matrix's value type: `float32` halves its memory (N = 100,000: 20 GB, not 40), each distance rounded once to the nearest float, so costs and scores move by about 6e-8 of themselves and medoids and labels can change; a distance beyond float32's range (3.4e38) stops the run. Independent of `--dtype`; value aliases as `--dtype`'s | `float64` |
| `--ram-limit <size>` | The memory the run plans for, e.g. `2GiB`, `500M`, `1.5G`: it sets the threads, when the distance matrix is mapped to a file and when Parquet and Arrow IPC series stream through `clara`; see below | 0: automatic |

The option names of DTW-C++ 1.0 (Nc, probName, in, out, skipRows, skipCols, maxIter, Nrep, bandwidth, distMat and
their other spellings) still work, hidden from `--help`: each prints one warning naming its 2.0 flag. Its range of
cluster counts, i..j, is refused: run `dtwc_cl` once per k.

### Clustering Method

| Flag | Description | Default |
|------|-------------|---------|
| `-m, --method <string>` | Clustering method | `auto` |
| `--max-iter <int>` | Maximum iterations (at least 1; `0` exits 1 before the data is read) | 100 |
| `--n-init <int>` | Number of random restarts (PAM/kMedoids; at least 1) | 1 |

Available methods: `auto`, `pam`, `onebatch` (alias `obp`), `clara`,
`kmedoids`, `mip`, `lrcore` (alias `lr`), `hierarchical` (alias `hclust`),
and `tadpole`. On `--device cpu`, `auto` runs `pam` for up to 5,000 series and
`clara` above that; on `--device gpu` and `--device cpu+gpu` it runs `pam` at any size,
since the GPU fills the matrix PAM reads (on `cpu+gpu` the CPU's threads fill their part).

### DTW Options

| Flag | Description | Default |
|------|-------------|---------|
| `-b, --band <int>` | Sakoe-Chiba band width (-1 = full DTW) | -1 |
| `--metric <string>` | Pointwise distance metric | `l1` |
| `--variant <string>` | DTW variant | `standard` |
| `--missing-strategy <string>` | Missing-data strategy: `error`, `zero_cost`, `arow`, `interpolate` (aliases: `zero-cost`, `zerocost`) | `error` |

Under `zero_cost`, `arow` and `interpolate`, a series with no observed value (every value NaN) is an error: drop it.

Available metrics: `l1`, `euclidean` and `squared_euclidean` (aliases: `sqeuclidean`, `l2sq`).

Available variants: `standard`, `ddtw`, `wdtw`, `adtw`, `softdtw` (alias
`soft-dtw`), `msm`, and `twe`.

### DTW Variant Parameters

| Flag | Description | Default |
|------|-------------|---------|
| `--wdtw-g <float>` | WDTW logistic weight steepness | 0.05 |
| `--adtw-penalty <float>` | ADTW non-diagonal step penalty | 1.0 |
| `--sdtw-gamma <float>` | Soft-DTW smoothing parameter | 1.0 |
| `--msm-c <float>` | MSM split/merge cost | 1.0 |
| `--twe-nu <float>` | TWE stiffness | 0.001 |
| `--twe-lambda <float>` | TWE edit penalty | 1.0 |
| `--mv-mode <string>` | Multivariate mode (`dependent`, `independent`) for Arrow IPC inputs carrying schema `ndim > 1` (CSV inputs are univariate only) | `dependent` |

### Sampling-method options

| Flag | Description | Default |
|------|-------------|---------|
| `--sample-size <int>` | Subsample size (-1 = auto) | -1 |
| `--n-samples <int>` | Number of independent subsamples | 5 |
| `--seed <int>` | Invocation-local seed for stochastic clustering (PAM, kMedoids, OneBatchPAM, CLARA) and the MIP warm start | 42 |

The default seed is identical across the C++, Python, MATLAB, sklearn, and CLI
seed-aware routes. Supplying `--seed` does not consume the legacy process-global
FastPAM engine. Valid CLI seeds are integers from 0 through `UINT64_MAX`.

Integers, on the command line and in a configuration file, are read as decimal: `010` is 10. An empty number, such as that of an unset shell variable (`--band "$BAND"`), is an error.

### The memory limit

`--ram-limit` is the memory the run plans for. Units are binary and
case-insensitive: `K`/`KB`/`KiB` through `T`/`TB`/`TiB`; a fraction of a byte
rounds up, so a nonzero value never reads as 0; malformed, negative, or
overflowing values are errors. `0`, the default, is automatic: 90 % of the
physical memory available when the run starts, or of the Linux cgroup v2 limit
of the process when that is lower (which a SLURM job's memory request sets). It
is a plan, not an operating-system limit on the run's resident memory: a run may
use about a tenth more, more with series longer than it planned for; the program's
own memory (its code, libraries and tables, a few megabytes) lies outside the plan;
MIP's and LR-core's solver memory is not planned.

The run plans its memory once, when it first knows the size of the input. It first sets
aside working space for the threads (the *reserve*). What is left (the *data cap*) holds
the series, the distance matrix and any method-specific tables. Then it picks the first of
these that fits:

- the series go into RAM on every thread where they fit in the data cap beside
  the distance matrix's N(N+1)/2 values (8 bytes each, 4 under
  `--matrix-dtype float32`);
- a matrix that does not fit beside them is mapped to `<name>.dtwm` (but not
  TADPole's, whose cache of the pairs stays in RAM) where the
  run has an output directory: in the `--checkpoint` directory when one is
  given, else in the output directory. It is filled slab by slab: a slab is an
  eighth of what the series leave of the limit, at most 1 GiB, the next one
  read ahead and the finished one written back, so each page of the file is
  written while its slab runs and not again. A new file is not written before
  its fill: its header records the rows written, which a slab advances once the
  slab before it is on the disk. A run without an output directory (even with
  `--checkpoint`), one that reads `--dist-matrix`, a CUDA run with `--gpu-precision auto`
  and a binary built without LLFIO hold the matrix in RAM;
- otherwise FastCLARA streams a Parquet or Arrow IPC file within the data cap on
  every thread, where it can (below);
- otherwise the series load on the most threads whose working set fits beside
  them (and a matrix held in RAM), fitted once for the whole run.

`-v` prints the plan: `Memory plan: budget B bytes, reserve R bytes (T of N
threads, P bytes each for series of up to L time steps), data cap C bytes:
<route>`. An explicit limit that cannot hold the run is refused before any work,
naming what the run holds beside the working set. In RAM the refusal's "at least
N bytes" is the least limit that runs. On a stream the stream's own floor (the
sampled rows, a sample's PAM, a record batch) comes on top: the stream checks it
within the data cap, and its refusal names the data cap as `--ram-limit` (the
limit less the reserve, which the refusal then says). A stream keeps the
requested threads, so fewer threads (`OMP_NUM_THREADS`) make its reserve
smaller. The automatic limit refuses no plan (a stream's own floor can still refuse). With `--method auto` the run takes
`clara` also where `pam`'s matrix can neither stay in RAM nor be mapped: the
method follows the limit (`clara` below the switch, `pam` above it), and the
threads and the clustering are each method's, so just above the switch `pam`
may run on fewer threads than `clara` did just below it. A binary built without
LLFIO knows no memory available: there the automatic limit plans nothing, and
the series and the matrix go into RAM on every thread.

`-v`'s `Data loaded` line and the run report's `read` row say, in the same words, how an Arrow IPC file's series are
held once read into RAM: `mapped` (llfio), `read into memory (no llfio)`, `decoded (lz4, 8 record batches)` (also
`zstd`, `big-endian` or `misaligned`: why a record batch cannot be viewed in place; `3 of 8 record batches` where only
some cannot), or `a copy as float32` (`float64`: the `--dtype` is not the file's). A streamed run reads none of them,
and a text or Parquet input names nothing.

A run whose memory the system refuses all the same (Windows past its commit
limit, Linux under `ulimit -v` or strict overcommit) stops with an error naming
the stage it was in (`check`, `plan`, `read`, `storage`, `fill`, `cluster` or `write`;
`pam`, `kmedoids` and a `clara` that samples every series fill the distance matrix
in `fill`, every other method inside `cluster`),
its memory plan and what the plan holds in RAM, the process's peak resident
memory (mapped files' pages included) and the ways out that hold less in that
run, once it has given its memory back. The plan is "none yet" until it is
made: from an Arrow IPC file's walk or Parquet metadata, else from the series
once read (a text file's while it is read). A reader's or a library's
refused allocation (nanoarrow's, Arrow's, a map llfio cannot make) is reported
the same way, but for one inside LZ4 decompression, which stays an `IOError`
("LZ4F_decompress(...) failed"): nanoarrow drops LZ4F's error code. Under
Linux's default overcommit a run over a cgroup's limit (a SLURM job's memory)
gets no message: the kernel's OOM killer ends it. Where the system refuses
memory on a thread's stack or in the process's start-up, the process ends
without its error or a run report (Windows 0xC0000409 or 0xC00000FD; Linux, at start-up,
libgomp's own message).

### RAM-limited Parquet FastCLARA

For Parquet input the plan is made before the selected column payload is
loaded. The CLI reads schema and row-group metadata, resolves
`--method auto` from the logical series count, and estimates the peak needed to
decode and materialise the selected column at the requested `--dtype`. If that
estimate fits the data cap, the ordinary resident reader is used. If it does not
fit, the only supported streaming route is non-full FastCLARA over one Parquet
file of one series per row: a `List<Float32/Float64>` or
`LargeList<Float32/Float64>` column with one list cell per series, or several
Float32/Float64 columns. The automatic limit streams only there, for a sample
smaller than N and without `--checkpoint` or `--dist-matrix`: elsewhere the series
load on the threads that fit. An explicit `--ram-limit` is fail-closed:

- one-column (one series), Parquet-directory, and non-CLARA requests whose
  series do not fit beside one thread's working set stop before payload
  materialisation and explain how to convert the input or raise the limit;
- the sampled rows are read once, then the file once more for the assignment,
  a batch of row groups at a time (the next batch decoding while one is assigned,
  when two fit); every read decodes about 1 MiB of values at a time. The data cap
  must hold the sampled rows beside one decode, a sample's PAM beside them, then
  the `n_samples` × k medoid series, 8 bytes of labels per row and sample
  and of nearest distance per sample for a block of 65,536 rows, one decode and a batch of whole row groups, and the series'
  names and labels written after the stream; a smaller one fails, naming the
  bytes (as `--ram-limit`), with guidance to rewrite smaller row groups or raise
  it;
- a CLARA sample size that resolves to all N series is rejected while the file
  is over budget, because its full-data PAM fallback cannot stream;
- with `--device gpu` the samples fill on the GPU, and with CUDA each streamed
  chunk's assignment runs there too, reading the chunk's series where they lie (an
  Arrow IPC record batch's too: no copy of them is made), the data cap holding the
  medoids beside the GPU's staging of them and each chunk beside its staging
  (Metal assigns on the CPU, which `-v` says); `--device cpu+gpu` does not stream: a
  streamed batch is assigned on one device, so the run exits 1 naming that; and
- `--dtype f32` keeps the sample, medoid, and assignment chunks in Float32;
  DTW recurrence arithmetic is Float32, while returned distances and the
  accumulated objective are stored in double.

The data cap covers what the streamed run holds: library metadata and fixed
process overhead (the code, thread stacks, the allocators' first pages) are
outside it, and so is a GPU runtime's own host memory. An Arrow IPC file streams as Parquet does where RAM would hold its
series outside the page cache (decoded, read without LLFIO, or in the other
`--dtype`): FastCLARA reads it a record batch at a time; a mapped file's values are
not streamed. With `--device gpu` the plan counts the GPU's staging buffer for
every input (CUDA: the series padded to the longest, 8 bytes a value, 4 under
`--gpu-precision fp32`, or for FastCLARA's assignment its pipeline's pinned
buffers; Metal: the series and the matrix as floats, plus the planner conservatively prices an owned copy for Arrow IPC views even though `Problem`'s Metal fill now reads views via `SeriesAt` spans into FP32 staging): CUDA reads the views where they lie and makes no copy. Other inputs (CSV/TSV, a CSV directory) are
always read whole; the plan then sets the threads and where the distance matrix is
held. A run gives its threads' scratch back, CUDA's staging and device buffers
among it, as it starts and when it ends.

### OneBatchPAM and TADPole options

| Flag | Description | Default |
|------|-------------|---------|
| `--batch-size <int>` | OneBatchPAM objective batch size (-1 = logarithmic auto, raised to k); an explicit size below k is an error | -1 |
| `--dc <float>` | TADPole density cutoff, a distance in the units of the DTW distances. Omitted or negative: chosen from a sample ([algorithms](../../method/algorithms/#tadpole)); 0, NaN and inf are errors, and so is a cutoff that leaves every series without a neighbour when 1 < k < N | -1 (auto) |

### Hierarchical Clustering Options

| Flag | Description | Default |
|------|-------------|---------|
| `--linkage <string>` | Linkage criterion: `single`, `complete`, `average` | `average` |

`hierarchical` takes at most 2,000 series; above that use `pam` or `clara`.

### MIP Solver Options

| Flag | Description | Default |
|------|-------------|---------|
| `--solver <string>` | MIP solver: `highs`, `gurobi`. On a build without Gurobi, `gurobi` exits 1 naming the flag rather than solving with HiGHS | `highs` |
| `--mip-gap <float>` | Optimality gap tolerance | 1e-5 |
| `--time-limit <int>` | Solver time limit in seconds (-1 = unlimited) | -1 |
| `--no-warm-start` | Disable FastPAM warm start | off |
| `--numeric-focus <int>` | Gurobi NumericFocus (0-3) | 1 |
| `--mip-focus <int>` | Gurobi MIPFocus (0-3) | 2 |
| `--verbose-solver` | Show MIP solver log output | off |
| `--lr-max-nodes <int>` | Branch-and-bound node cap of `--method lrcore` | 2000000 |

### CSV and Parquet Parsing

| Flag | Description | Default |
|------|-------------|---------|
| `--skip-rows <int>` | Number of header rows to skip: leading lines of text, leading rows of Parquet | 0 |
| `--skip-cols <int>` | Number of leading columns to skip: fields of text, columns of Parquet | 0 |
| `--delimiter <char>` | Field delimiter, one character | inferred: tab for `.tsv`/`.txt`, else `,` |

`--skip-rows` and `--skip-cols` apply to CSV/TSV and Parquet input, `--delimiter`
to CSV/TSV only; one on an input it cannot apply to (Arrow IPC, or `--delimiter`
on Parquet) is an error rather than an option silently ignored, and so is a
negative `--skip-rows` or `--skip-cols`.

### Distance Matrix and Checkpointing

| Flag | Description | Default |
|------|-------------|---------|
| `--dist-matrix <path>` | Path to precomputed distance matrix CSV | — |
| `--not-computed <string>` | What marks a pair the `--dist-matrix` file never computed: `nan` (an empty field or NaN), `negative` (also any value below 0, as v1.0.0 wrote `-1`) | `nan` |
| `--checkpoint <path>` | Checkpoint directory: `<name>.dtwm` is saved there and resumed from | — |
| `--checkpoint-interval <rows>` | Needs `--checkpoint`: save the checkpoint every N completed distance-matrix rows | 0 (save once, at the end) |

The checkpoint is one file, `<dir>/<name>.dtwm` ([Checkpointing](checkpointing.md)). Give runs that are running at the same time different names or directories. Without `--checkpoint-interval` (or with `0`) it is written once, after clustering (a method that computes no distance matrix writes no checkpoint: `onebatch`; `tadpole` keeps the pairs it computes in a cache of its own and exits 1 on `--checkpoint` before any data is read, so give it a complete matrix with `--dist-matrix` instead; non-full `clara` refuses `--checkpoint`, below). With a non-zero interval, `fill_distance_matrix` saves it after every `<rows>` completed matrix rows (rounded up to the lane width, 16 rows of doubles where the lanes are 128 bytes), so an interrupted run resumes from the last save instead of recomputing the whole matrix; it requires `--checkpoint <dir>` and exits 1 without it, before any data is read. The first save writes the whole matrix, each later one only the rows filled since, in place: a fill writes at most twice the matrix's bytes, and the end-of-run save once more. A checkpoint for other data or settings, or a damaged one, stops the run with exit status 1 before anything is computed; it is never recomputed over.

A `--dist-matrix` file that cannot be loaded (missing, unreadable, empty, not square, not symmetric, with a row count other than the number of input series, or with a negative entry, which no `--variant` gives (under `softdtw` the matrix holds the Soft-DTW divergence), unless `--not-computed negative` reads it as a pair to compute, or with a diagonal entry that is not 0) and a checkpoint that cannot be saved are errors: `dtwc_cl` exits 1 with a message naming the option and the path, rather than warning and carrying on. The `--checkpoint` directory is created, or found not to be a directory, before any data is read; the end-of-run save comes before the result files, but a save that fails (a full disk) is reported only once they are written, so the results stay. `--dist-matrix` and `--checkpoint` each supply the matrix: given both, `dtwc_cl` exits 1 before any data is read.

TADPole's pruning schedule avoids eagerly filling all pairs, storing only
unevaluated exact pairs in sparse sorted per-row vectors (`upper_cache`/`lower_cache`)
plus up to 16 tight UB seeds per point (`upper_ub`/`lower_ub`) in RAM; `dtwc_cl`'s
memory plan still conservatively prices the worst-case pair cache in RAM, and TADPole's
storage is never memory-mapped. TADPole reads a `--dist-matrix` only when it is complete: on one with pairs not
computed it exits 1, as it would read none of it and compute every pair again.
OneBatchPAM is the exception:
its fixed O(Nm) table never allocates the Problem distance matrix, so it refuses
`--dist-matrix` and neither reads nor writes a `--checkpoint`. If the
series and the matrix do not fit within an explicit `--ram-limit` in a binary
built without LLFIO, the CLI refuses the run before any distance is computed:
its message says the build cannot map the matrix (`DTWC_ENABLE_LLFIO=OFF`) and
names the ways out, raising the limit, `--dtype float32` and `--method clara`.

Non-full FastCLARA is also parent-matrix-free: only its current subsample PAM
owns an O(s²) matrix, while full-data assignment evaluates N×k configured DTW
distances directly. It therefore rejects `--checkpoint` and `--dist-matrix`,
which would otherwise load or save unused O(N²) state. If `--sample-size`
resolves to N, FastCLARA deliberately becomes one full-data PAM run and the
ordinary distance-storage/checkpoint rules apply. RAM-limited streaming always
uses a non-full sample.

The mapped matrix is `<name>.dtwm`, in the `--checkpoint` directory when one is
given (it is then the checkpoint) and in the output directory otherwise. It
resumes automatically when its magic, version, exact length, N, SHA-256
fingerprint of the data and distance settings and value type (`--matrix-dtype`)
match, the rows it records as written kept and the rest computed; a file of other
data, settings or value type is `InvalidInput` (the message names the
value type that reads it) and a damaged or earlier-layout one `IOError`, both
before any cached distance is read. `--dist-matrix` (a CSV matrix) is read into
RAM: a matrix over an explicit `--ram-limit` is rejected before the `--dist-matrix` file is
opened, and the automatic limit keeps it in RAM. CUDA
mmap and checkpoint runs must select explicit `--gpu-precision fp32` or `fp64`:
CUDA's `auto` depends on the GPU, so it is not a stable cache identity (Metal's
`auto` is FP32).

### GPU Options

| Flag                       | Description                                  | Default |
|----------------------------|----------------------------------------------|---------|
| `-d, --device <string>`    | Compute device: `cpu`, `gpu`, `gpu:N` (`cuda`, `cuda:N` are the same; CUDA on NVIDIA, Metal on macOS), `cpu+gpu`, `cpu+gpu:N` (the distance matrix's fill and FastCLARA's assignment pass split between the CPU and a CUDA GPU) | `cpu`   |
| `--gpu-precision <string>` | GPU kernel precision. Alias: `--gpu-dtype`. Values: `auto`, `fp32`/`f32`/`float32`, `fp64`/`f64`/`float64`/`double` | `auto` |
| `--gpu-share <number>`     | `cpu+gpu`: the GPU's share of the work, in [0, 1]; `-1` measures it at the start of the work, and a value forces it. A share outside [0, 1], and a forced share on a device other than `cpu+gpu`, exit 1 | `-1` |
| `--fallback`               | Run on the CPU a GPU request that cannot be honoured (no GPU backend or device, a variant, missing-data strategy or precision the kernels lack, a method with no GPU path), saying so on stderr and in the report; without it that request exits 1 | off |

On `--device gpu` the GPU fills the distance matrix, so the methods that read one
run there: `pam`, `kmedoids`, `mip`, `lrcore`, `hierarchical`, and `clara`, whose
sample matrices fill on the GPU (with CUDA its assignment of every series runs
there too). `onebatch` and `tadpole` compute on the CPU as they go, so they exit 1
on `gpu` naming the methods that use it. A variant other than `standard`, a missing-data strategy, `--dtype
float32`, and on Metal a GPU index other than 0 or `--gpu-precision fp64`, exit 1
before the input is read; a build without a GPU backend refuses `gpu` naming the
build flag, and so does a machine with no usable GPU, or no GPU `N` (the device is
asked for before the input is read, so beside `--checkpoint` it is the device that is
refused, not the `--gpu-precision` rule above).

`--fallback` makes the device a wish. Each refusal in the paragraph above, and a
`cpu+gpu` request a build or a streamed run cannot take, then runs on the CPU
instead of exiting 1: one line on stderr, `[dtwc] <device> requested: <reason>; running on
cpu (fallback)` (the device asked for: `gpu`, `gpu:1`, `cpu+gpu`), and the run report's
configuration row says `device cpu (<device> requested; fallback: <reason>)`, so a
fallback is never silent. Only what is known
before a series is read falls back: a failure once the GPU has begun (out of memory,
a CUDA call that fails) still exits 1. `dtwc_cl --device gpu --fallback ...` is the
command that uses the GPU where there is one and the CPU where there is none; the
[Devices](../../guides/devices/) page has the rule. `--device hpc` exits 1, with
`--fallback` too: `dtwc_cl` computes where it runs.

`--device cpu+gpu` (a CUDA build with a device) fills the distance matrix of those
methods on the CPU's threads and the GPU at once, and splits FastCLARA's assignment
pass between them; the samples of a smaller `clara` fill on the GPU alone. It exits 1
naming why for `onebatch` and `tadpole` (they compute on the CPU as they go), for a
streamed run, for a build without CUDA (Metal has no kernel for that pass), and for
what `gpu` refuses. `--gpu-share <s>` sets the split. `-1`, the default, measures the
share where the work starts; a value in [0, 1] forces it; any other value, and a
forced one on another device, exits 1. One key serves both uses: for the distance
matrix the share is a rate share (the GPU's rate over the two devices' sum, which the
fill rounds to whole blocks of rows), for FastCLARA's pass the fraction of the series
the GPU takes. A measured share is a timing: it differs a little between runs, and
under `--gpu-precision fp32` can differ from run to run. `-v` and the run report print
the share a run used and how it was set (`share 0.3413173652694611, recorded`,
`calibrated` or `forced`); giving it back as `--gpu-share` repeats the run's split.
A forced share does not reach everything in a fill: the slabs before the one that
would measure take a recorded ratio (0.341 under FP64, 0.871 under FP32) in a forced run
too, so `--gpu-share 0` is not "CPU only" there and `--gpu-share 1` not "GPU only";
`--device cpu` and `--device gpu` are the ways to run one device. The rule, its
limits and what the results guarantee are on the [Devices](../../guides/devices/)
page. A SLURM job
runs a `job.toml` with `dtwc_cl --config`: Python's `dtwcpp.cluster(..., device="hpc")`
writes and submits one, through `bash scripts/slurm/slurm_remote.sh submit-job`
([SLURM](slurm.md)).

### Configuration Files

| Flag | Description |
|------|-------------|
| `--config <path>` | TOML or YAML configuration file (UTF-8 BOMs stripped automatically; UTF-16 BOMs rejected) |
| `--print-config` | Write all settings as quoted TOML `key = value` lines (without checking cross-option compatibility) and exit |

See [Configuration Files](configuration.md) for full details and examples.

## Output Files

The CLI writes the following files to the output directory:

| File | Content |
|------|---------|
| `<name>_labels.csv` | Header `name,cluster`: each series' name and cluster |
| `<name>_medoids.csv` | Header `cluster,medoid_index,medoid_name`: each cluster's medoid |
| `<name>_silhouettes.csv` | Header `name,cluster,silhouette` (only when a full distance matrix is materialised) |
| `<name>_distance_matrix.csv` | Full pairwise distance matrix, no header (only when materialised) |
| `<name>_report.txt` | The run report, written last (none with `--no-report`): plain text in eight sections, the run (status, start and end, version and build, the resolved configuration, the command that repeats it, wrapped at 100 columns: join its lines), the machine (host, OS, CPU and cores, SIMD, RAM, a GPU run's GPU), the memory plan (budget, reserve, data cap, route, what the plan holds in RAM, the process's peak resident memory, mapped files included), the input, a table of the stages (`check`, `plan`, `read`, `storage`, `fill`, `cluster`, `write` and the silhouettes within it: wall seconds, share, CPU utilisation, peak memory), the algorithm (iterations, the stopping criterion), the result (cost, mean silhouette, cluster sizes, medoids) and notes. `dtwc_cl` prints its path as `Report:` |

`cluster` and `medoid_index` are counted from 0, while the rows of a single text file are named 1..N ([Supported data](../supported-data/)): `medoid_index` 3 is the fourth series. The `Series:` line of the results block says how many series were read, so a header row read as a series shows.

`<name>` may not hold `/` or `\`, nor, on Windows, any of `: * ? " < > |` or a control character. The output and checkpoint directories are checked for writability before anything is computed.

In the labels, medoids and silhouettes files a series name that holds a comma, a
double quote or a line break is quoted, as RFC 4180 does.

If an output file cannot be written in full (a full
disk, a file-size quota), `dtwc_cl` exits 1 and names the file; a file named in
that message is incomplete. A silhouette that is undefined (fewer than two clusters
realised) is only a warning; `-k 1` writes no silhouettes file.

A run that fails once its first checks have passed (in any stage but `check`) writes
`<name>_report.txt` up to the failing stage, its status `FAILED in stage <stage>: <error type>`
and the error in its notes, then exits 1 with the same `Error:` line as without a report;
a failure in `check` (a missing `-k`, a `--checkpoint` that is no directory) writes
no report. The stage table's times and the machine's facts differ from run to run: the
report is the run's own account, and no other file holds them. On SLURM,
`slurm_remote.sh download` brings back the whole `results/` directory, reports
included; a Python `device="hpc"` job's (`download-cluster`) brings back its labels, medoids and report.

RAM-limited Parquet or Arrow IPC streaming writes labels and medoids, but deliberately does
not materialise the dense matrix merely to produce distance or silhouette CSVs.
Rows take their names from the file's first string column (an Arrow IPC file's `name`
column), else `series_0`, `series_1`, and so on. For the same
seed/configuration, streamed and resident list-column runs produce
byte-identical label and medoid files.

## Examples

### Basic k-medoids clustering

```bash
dtwc_cl -i data.csv -k 5 --method pam --max-iter 200
```

### DDTW with Sakoe-Chiba band

```bash
dtwc_cl -i data.csv -k 3 --variant ddtw --band 10
```

### Weighted DTW with custom steepness

```bash
dtwc_cl -i data.csv -k 5 --variant wdtw --wdtw-g 0.1
```

### Scalable clustering with FastCLARA

```bash
dtwc_cl -i large_dataset.csv -k 20 --method clara --sample-size 500 --n-samples 10
```

### RAM-limited Parquet FastCLARA

```bash
# one row per series: `series` is List<Float32/Float64> or LargeList<Float32/Float64>
# (a file of several Float32/Float64 columns streams too, without --column)
dtwc_cl -i large_dataset.parquet --column series -k 20 --method clara \
  --sample-size 500 --n-samples 10 --ram-limit 2GiB
```

### Hierarchical clustering with single linkage

```bash
dtwc_cl -i data.csv -k 5 --method hierarchical --linkage single
```

### MIP exact solution with Gurobi

```bash
dtwc_cl -i data.csv -k 3 --method mip --solver gurobi --mip-gap 1e-6 --time-limit 300
```

### GPU-accelerated distance matrix

```bash
dtwc_cl -i data.csv -k 5 --device gpu --gpu-precision fp32 -v
```

### Using a TOML or YAML configuration file

```bash
dtwc_cl --config config.toml
dtwc_cl --config config.yaml
```

### Distance checkpoint

```bash
# Save <name>.dtwm to ./checkpoints at the end; the same command, run again, resumes from it
# (--checkpoint-interval 100 also saves it during the fill)
dtwc_cl -i data.csv -k 5 --method pam --checkpoint ./checkpoints
dtwc_cl -i data.csv -k 5 --method pam --checkpoint ./checkpoints
```

All flags are case-insensitive for enum values (e.g., `--method PAM` works the same as `--method pam`).
