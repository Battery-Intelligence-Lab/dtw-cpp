# Sample Data & Fixtures

- `data/dummy/` (`data_1.csv`–`data_25.csv`): Synthetic time-series CSV fixtures
  authored by the DTWC++ maintainers for unit tests and examples, distributed under
  DTWC++'s BSD-3-Clause licence (see the root `LICENSE` file). Keeping non-data
  files outside `data/dummy/` allows `DataLoader` tests to ingest the folder
  directly.
- `data/benchmark/`: Documentation and `.gitignore` for optional local UCR archive
  runs (see `data/benchmark/readme.md`).
