---
title: Configuration Files
weight: 9
---

# Configuration Files

`dtwc_cl --config` reads a TOML or a YAML file. Both go through CLI11's own
configuration interface, so the two formats are interchangeable and share one
set of keys, defaults, validators, and deprecation warnings. The format is
detected from the file content, not the extension.

The [live CLI reference](../cli/) is the source of truth for option semantics,
accepted values, defaults, and aliases.

## Precedence

**A value given on the command line always wins over the same key in a
configuration file.** The file supplies only the options you did not pass
explicitly. A key that matches no live option is an error, not a comment: the
run stops instead of silently ignoring the setting.

## Writing one: `--print-config`

`--print-config` writes every setting of the command line it ends as quoted
TOML (`key = value`), and exits without checking cross-option compatibility or
reading any data:

```bash
dtwc_cl -i data.csv -k 5 --method clara --seed 7 --print-config > job.toml
dtwc_cl --config job.toml                 # the same run
dtwc_cl --config job.toml -k 6            # the file, with k overridden
```

> **Windows PowerShell note:** `dtwc_cl --config` accepts UTF-8 BOMs (and
> rejects UTF-16 BOMs clearly), though in PowerShell 5.1 redirecting with
> `> job.toml` or `Out-File` defaults to UTF-16 LE; write UTF-8 instead
> (`Out-File -Encoding utf8 job.toml`, or `-Encoding utf8NoBOM` in PowerShell 7+).

Every key appears, at its default when you did not set it, so the file is a
complete record of the run. Enum values are written by their canonical name
(`--metric sqeuclidean` is written `metric = "squared_euclidean"`) and a
deprecated spelling by its canonical key. `dtwc_cl --print-config` alone prints
the defaults. The same keys are the fields of the C++ `dtwc::Config` that
`dtwc::run` takes (`dtwc/config.hpp`).

## TOML

TOML support needs no optional dependency:

```bash
dtwc_cl --config examples/cpp/config.toml
```

For ordinary options, the TOML key is the canonical long flag without the
leading `--`; for example, `--n-clusters 5` becomes `n-clusters = 5`.
The deprecated key `clusters` remains accepted with a warning, but new files
should use `n-clusters`.

## YAML

YAML needs the optional fkYAML dependency, enabled by default
(`-DDTWC_ENABLE_YAML=ON`). In a build configured with `-DDTWC_ENABLE_YAML=OFF`,
a YAML file is refused with `<file>: built without YAML support; use TOML, or rebuild with -DDTWC_ENABLE_YAML=ON`
rather than being misread:

```bash
dtwc_cl --config examples/cpp/config.yaml
```

Keys are spelled exactly as in TOML; only the syntax differs
(`n-clusters: 5` instead of `n-clusters = 5`). A YAML sequence supplies repeated
values for one option, and a nested mapping is read the way a TOML table is.
Anything with no CLI11 equivalent is rejected: a nested sequence or a null value
with the offending key path, a non-mapping document or several documents in one
file with the file's name. The example above is
the same run as
[`examples/cpp/config.toml`](https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/examples/cpp/config.toml),
written in YAML.

Canonical keys and aliases represented by the live CLI are:

| Area | Long flags / TOML keys |
|---|---|
| Input/output | `--input`, `--output`, `--name`, `--column`, `--dtype`, `--data-precision`, `--data-type`, `--matrix-dtype`, `--skip-rows`, `--skip-cols`, `--delimiter`, `--ram-limit` |
| Clustering | `--n-clusters`, `--method`, `--max-iter`, `--n-init`, `--seed` |
| Distances | `--band`, `--metric`, `--variant`, `--missing-strategy`, `--mv-mode`, `--wdtw-g`, `--adtw-penalty`, `--sdtw-gamma`, `--msm-c`, `--twe-nu`, `--twe-lambda` |
| FastCLARA/OneBatch/TADPole | `--sample-size`, `--n-samples`, `--batch-size`, `--dc` |
| Hierarchical | `--linkage` |
| Exact solvers | `--solver`, `--mip-gap`, `--time-limit`, `--no-warm-start`, `--numeric-focus`, `--mip-focus`, `--verbose-solver`, `--lr-max-nodes` |
| Device/storage | `--device`, `--gpu-precision`, `--gpu-dtype`, `--gpu-share`, `--fallback`, `--dist-matrix`, `--not-computed`, `--checkpoint`, `--checkpoint-interval` |
| Diagnostics | `--verbose`, `--no-report` |

Use canonical keys (`dtype`, `gpu-precision`) rather than their aliases in new
files. The repository's example is
[`examples/cpp/config.toml`](https://github.com/Battery-Intelligence-Lab/dtw-cpp/blob/main/examples/cpp/config.toml).

`checkpoint` names the directory of the distance checkpoint `<name>.dtwm`, which
loads on startup and saves on completion. A non-zero `checkpoint-interval`
additionally saves it every N completed distance-matrix rows and requires
`checkpoint`; `0`, the default, saves once at the end.

These four flags control the command invocation rather than the clustering
payload and are passed on the command line: `--help`, `--version`, `--config`
and `--print-config`.

Current method values are `auto`, `pam`, `onebatch`, `clara`, `kmedoids`,
`mip`, `lrcore`, `hierarchical`, and `tadpole`. Current variants are
`standard`, `ddtw`, `wdtw`, `adtw`, `softdtw`, `msm`, and `twe`.
