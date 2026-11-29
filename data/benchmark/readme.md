## Benchmarking Data

The data used for benchmarking this project is the UCR Time Series Archive ([Dau et al., 2019](https://doi.org/10.1109/JAS.2019.1911747)). This can be found and downloaded from the UCR Time Series Classification Archive website at: https://www.cs.ucr.edu/~eamonn/time_series_data_2018/

The data should be downloaded and unzipped into the `data/benchmark` folder if you would like to run the benchmarking tests.

**Note:** `dtwc_cl`, Python (`dtwcpp`), and MATLAB (`+dtwc`) read `.tsv` files directly; for faster repeated loading on large suites you can optionally convert downloaded UCR TSV files into Parquet with `benchmarks/convert_ucr.py`, as outlined in the [Supported data formats guide](https://battery-intelligence-lab.github.io/dtw-cpp/getting-started/supported-data/).

## Benchmarking Tests
This library was benchmarked against other DTW clustering packages: [tslearn](https://tslearn.readthedocs.io/en/stable/gen_modules/clustering/tslearn.clustering.TimeSeriesKMeans.html), [DTAIDistance](https://dtaidistance.readthedocs.io/en/latest/), and [aeon](https://www.aeon-toolkit.org/).
