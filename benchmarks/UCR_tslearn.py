## @file UCR_tslearn.py
## @brief Benchmark tslearn TimeSeriesKMeans clustering runtime across UCR datasets.
## @author Volkan Kumtepeli
## @author Rebecca Perriment
## @date 02 Dec 2022

# This script is used for testing timings of the TSlearn clustering package using k-means.
# It reads time series data, performs clustering using TimeSeriesKMeans, and records the time for each operation.

import pandas as pd
import glob
import time
from tslearn.clustering import TimeSeriesKMeans
import numpy as np  # numbas dependency of numpy version 1.2 or less

# Initialise dictionary to store timing data
timings_ts = {}

# read time series meta data (number of clusters)
meta = pd.read_csv("../data/benchmark/UCR_DataSummary.csv", index_col="Name")

# Define the path to the time series datasets
path = "../data/benchmark/UCRArchive_2018/"


# Create a text file to store timing data
with open("results_ts.txt", mode="w") as f:
    f.write("TSlearn Results \n")

# go through each time series collection and cluster with tslearn, recording time
for fname in glob.glob(path + "/*/"):
    name = fname[34:-1]  # Extract the dataset name

    df = pd.read_csv(
        path + str(name) + "/" + str(name) + "_TEST.tsv",
        sep="\t",
        header=None,
        index_col=0,
    )
    n_clusters = meta.loc[name]["Class"]

    t = time.time()  # Start time tracking

    # Perform clustering
    tslearn_res = TimeSeriesKMeans(n_clusters=n_clusters, metric="dtw").fit(df)

    # Calculate elapsed time
    t2 = time.time()
    timings_ts[name] = t2 - t

    towrite = f"{name}, {timings_ts[name]}"
    with open("results_ts.txt", mode="a") as f:
        f.write(towrite)
        f.write("\n")

    print(towrite)
