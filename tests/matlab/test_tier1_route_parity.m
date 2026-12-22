function tests = test_tier1_route_parity
%TEST_TIER1_ROUTE_PARITY MATLAB Tier-1 delegates routing and I/O semantics to C++.
%
%   Verifies that MATLAB Tier-1 matches C++ and Python names, signatures, and
%   behaviour against Tier-2 and cross-language fixture oracles. The Tier-2
%   oracles are the entry points Problem::cluster() itself calls, so a
%   MATLAB-side re-implementation cannot satisfy them by accident.
%
%   Run with: results = runtests('test_tier1_route_parity');

%> @file test_tier1_route_parity.m
%> @brief MATLAB Tier-1 delegates routing and I/O semantics to C++.
%> @author Volkan Kumtepeli
%> @date 02 Sep 2026
    tests = functiontests(localfunctions);
end

% -------------------------------------------------------------------------
%  Fixtures
% -------------------------------------------------------------------------

function setupOnce(testCase)
    testCase.TestData.mex_available = (exist('dtwc_mex', 'file') == 3); % 3 == MEX-file
    if ~testCase.TestData.mex_available
        bar = repmat('=', 1, 74);
        warning('dtwc:mexNotBuilt', ['\n' bar '\n' ...
            'SKIPPING dtwc Tier-1 route-parity tests.\n' ...
            'Reason: compiled gateway ''dtwc_mex'' not found on the MATLAB path.\n' bar]);
    end
    rng(42);
    % Two obvious clusters (rows = series); k = 2 is unambiguous.
    testCase.TestData.X = [ones(3, 8); 10 * ones(3, 8)] + 0.01 * randn(6, 8);
    testCase.TestData.k = 2;
    % A larger, less separable set so CLARA's subsampling actually iterates.
    testCase.TestData.Xbig = randn(30, 12) + kron((1:3)', ones(10, 12));
    if testCase.TestData.mex_available
        dtwc.device('cpu');
    end
end

function setup(testCase)
    assumeTrue(testCase, testCase.TestData.mex_available, ...
        'dtwc_mex MEX unavailable - skipping (see loud warning above).');
end

function prob = problem_with(X, name)
    prob = dtwc.Problem(name);
    prob.set_data(X);
end

% =========================================================================
%  Method routing lives in C++, and every C++ name is reachable
% =========================================================================

function test_every_cpp_method_name_is_reachable(testCase)
    X = testCase.TestData.X;
    k = testCase.TestData.k;
    names = {'pam', 'kmedoids', 'clara', 'onebatch', 'lrcore', 'tadpole', ...
             'hierarchical', 'hclust', 'auto'};
    skipped = 0;
    if mip_backend_available()
        names{end + 1} = 'mip';
    else
        skipped = 1;
    end
    for i = 1:numel(names)
        res = dtwc.cluster(X, k, 'Method', names{i});
        verifyClass(testCase, res, 'dtwc.Result', names{i});
        verifyNumElements(testCase, res.medoids, k, names{i});
        verifyNumElements(testCase, res.labels, size(X, 1), names{i});
    end
    assumeTrue(testCase, skipped == 0, ...
        'no exact MIP backend in this MEX - ''mip'' was not routed');
end

% =========================================================================
%  Ragged in-memory sources (cell of series), as C++ and Python accept
% =========================================================================

function test_ragged_cell_source_matches_the_tier2_route(testCase)
%   MATLAB Tier-1 must take the same ragged in-memory source
%   C++ load(series_type) and the Python list route take. The oracle is the
%   Tier-2 Problem + seeded FastPAM that Problem::cluster() itself calls (mirrors
%   tests/python/test_api.py::TestRaggedInMemorySource).
    ragged = {[0 0.1 0.2 0.3], [0.05 0.15], [9 9.1 9.2], [9.2 9.05 9.1 9.3 9.15]};
    res = dtwc.cluster(ragged, 2, 'Method', 'pam');
    verifyNumElements(testCase, res.labels, numel(ragged));

    oracle_prob = dtwc.Problem('dataset');
    oracle_prob.set_data(ragged);
    oracle = dtwc.fast_pam(oracle_prob, 2, 'MaxIter', 100, ...
                           'Seed', dtwc.default_random_seed());
    verifyEqual(testCase, res.labels, oracle.labels);
    verifyEqual(testCase, res.medoids, oracle.medoid_indices);
    verifyEqual(testCase, res.cost, oracle.total_cost, 'AbsTol', 1e-12);
end

function test_ragged_cell_source_honours_skip_rows_and_skip_cols(testCase)
%   In memory, SkipRows drops leading SERIES and SkipCols the leading values of
%   every series, as C++ load(series_type) and Python do, for a cell as for a matrix.
    ragged = {[7 7], [1 0 1], [2 5]};
    res = dtwc.cluster(dtwc.load(ragged, 'SkipRows', 1, 'SkipCols', 1), 2);
    trimmed = dtwc.cluster({[0 1], 5}, 2);
    verifyEqual(testCase, res.labels, trimmed.labels);
    verifyEqual(testCase, res.cost, trimmed.cost, 'AbsTol', 1e-12);

    err = capture_error(@() dtwc.cluster(dtwc.load({[0 1 2], 3}, 'SkipCols', 2), 2));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ...
        'load: SkipCols exceeds an in-memory series length.');
end

function test_ragged_cell_rejects_a_non_numeric_element(testCase)
    err = capture_error(@() dtwc.cluster({[1 2 3], 'oops'}, 2));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ['data{2} must be of class ''double'' ' ...
        '(got ''char''); convert with double(...) in MATLAB.']);
    % A matrix is not one series, with SkipRows or without: never flattened.
    for skip = 0:1
        err = capture_error(@() dtwc.cluster(dtwc.load({1:3, magic(3), 1:4}, 'SkipRows', skip), 1));
        verifyEqual(testCase, err.message, sprintf('data{%d} must be a vector: one series.', 2 - skip));
    end
end

function test_kmedoids_routes_to_problem_cluster_not_fast_pam(testCase)
%   Drift 1: 'kmedoids' collapsed into the FastPAM call. C++ routes it to
%   Problem::cluster() with Method::Kmedoids -- the oracle below.
    X = testCase.TestData.X;
    k = testCase.TestData.k;
    oracle = problem_with(X, 'dataset');
    oracle.set_band(-1);
    oracle.set_max_iter(100);
    oracle.set_n_clusters(k);
    oracle.set_method('kmedoids');
    oracle.cluster();

    res = dtwc.cluster(X, k, 'Method', 'kmedoids');
    verifyEqual(testCase, res.labels, oracle.labels());
    verifyEqual(testCase, sort(double(res.medoids)), sort(double(oracle.medoids())));
    verifyEqual(testCase, res.cost, oracle.find_total_cost(), 'AbsTol', 1e-12);
end

function test_pam_and_auto_match_seeded_fast_pam(testCase)
%   C++ routes 'pam' (and 'auto' below the CLARA threshold) to the seeded
%   FasterPAM with settings::DEFAULT_RANDOM_SEED.
    X = testCase.TestData.X;
    k = testCase.TestData.k;
    oracle = dtwc.fast_pam(problem_with(X, 'dataset'), k, ...
        'MaxIter', 100, 'Seed', dtwc.default_random_seed());
    for m = {'pam', 'auto'}
        res = dtwc.cluster(X, k, 'Method', m{1});
        verifyEqual(testCase, res.labels, oracle.labels, m{1});
        verifyEqual(testCase, res.medoids, oracle.medoid_indices, m{1});
        verifyEqual(testCase, res.cost, oracle.total_cost, 'AbsTol', 1e-12);
    end
end

function test_hclust_is_an_alias_of_hierarchical(testCase)
    a = dtwc.cluster(testCase.TestData.X, testCase.TestData.k, 'Method', 'hclust');
    b = dtwc.cluster(testCase.TestData.X, testCase.TestData.k, 'Method', 'hierarchical');
    verifyEqual(testCase, a.labels, b.labels);
end

% =========================================================================
%  Drift 4: max_iter must reach the CLARA branch
% =========================================================================

function test_clara_honours_max_iter(testCase)
%   Drift 4: MATLAB forwarded only 'Seed', so fast_clara's own default of 100
%   always won. The oracle is the same algorithm Problem::cluster() calls.
    X = testCase.TestData.Xbig;
    k = 3;
    for mi = [1 100]
        oracle = dtwc.fast_clara(problem_with(X, 'dataset'), k, ...
            'MaxIter', mi, 'Seed', dtwc.default_random_seed());
        res = dtwc.cluster(X, k, 'Method', 'clara', 'MaxIter', mi);
        verifyEqual(testCase, res.labels, oracle.labels, sprintf('max_iter=%d', mi));
        verifyEqual(testCase, res.cost, oracle.total_cost, 'AbsTol', 1e-12);
    end
end

% =========================================================================
%  Drift 6: the k <= N guard
% =========================================================================

function test_k_above_n_and_no_series_raise_the_cpp_messages(testCase)
    X = testCase.TestData.X;
    err = capture_error(@() dtwc.cluster(X, size(X, 1) + 1));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ...
        'cluster: k must not exceed the number of series.');
    for none = {dtwc.load(X, 'SkipRows', size(X, 1)), {}}
        err = capture_error(@() dtwc.cluster(none{1}, 2));
        verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
        verifyEqual(testCase, err.message, 'cluster: dataset is empty.');
    end
end

% =========================================================================
%  Drift 7: skip_cols / skip_rows on an in-memory source
% =========================================================================

function test_in_memory_skip_cols_is_honoured(testCase)
%   Drift 7: C++ erases the leading columns of an in-memory series; MATLAB
%   silently ignored skip_cols unless the source was a path.
    X = testCase.TestData.X;
    k = testCase.TestData.k;
    skipped = dtwc.cluster(dtwc.load(X, 'SkipCols', 3), k);
    trimmed = dtwc.cluster(X(:, 4:end), k);
    verifyEqual(testCase, skipped.labels, trimmed.labels);
    verifyEqual(testCase, skipped.cost, trimmed.cost, 'AbsTol', 1e-12);
    verifyNotEqual(testCase, skipped.cost, dtwc.cluster(X, k).cost, ...
        'skip_cols must change the distances');
end

function test_in_memory_skip_cols_beyond_the_series_is_rejected(testCase)
%   Drift 7, second half: a SkipCols longer than a series is refused, as C++ and
%   Python refuse it.
    X = testCase.TestData.X;
    err = capture_error(@() dtwc.cluster(dtwc.load(X, 'SkipCols', 99), 2));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ...
        'load: SkipCols exceeds an in-memory series length.');
end

function test_in_memory_skip_rows_is_honoured(testCase)
    X = testCase.TestData.X;
    dropped = dtwc.cluster(dtwc.load(X, 'SkipRows', 2), 2);
    trimmed = dtwc.cluster(X(3:end, :), 2);
    verifyEqual(testCase, dropped.labels, trimmed.labels);
    verifyEqual(testCase, dropped.cost, trimmed.cost, 'AbsTol', 1e-12);
end

% =========================================================================
%  Drift 3: Result.save writes the dataset's series names
% =========================================================================

function test_result_save_writes_dataset_series_names(testCase)
%   Drift 3: MATLAB hard-coded the ordinal 0..N-1; the C++/CLI writer emits
%   the names DataLoader assigned (1..N for a batch file), so the MATLAB
%   output was not byte-identical to the CLI's.
    f = [tempname '.csv'];
    fid = fopen(f, 'w');
    fprintf(fid, '0,0,0,0\n0,1,0,1\n20,20,20,20\n20,21,20,21\n');
    fclose(fid);
    cleanupFile = onCleanup(@() delete(f));

    outdir = [tempname '_save'];
    cleanupDir = onCleanup(@() remove_directory(outdir));

    res = dtwc.cluster(f, 2);
    res.save(outdir);
    [~, stem, ~] = fileparts(f);
    rows = readcell(fullfile(outdir, [stem '_labels.csv']));
    written = string(cellfun(@num2str, rows(2:end, 1), 'UniformOutput', false));
    verifyEqual(testCase, written, ["1"; "2"; "3"; "4"]);
end

function test_result_distance_matrix_is_the_saved_matrix(testCase)
%   Result.distance_matrix() (and plot()) reads the clustered Problem's matrix:
%   the one the Tier-2 route computes and save() writes (the CSV is
%   max_digits10, so exact), filled on demand after a matrix-free method.
    X = testCase.TestData.X;
    res = dtwc.cluster(X, 2);
    D = res.distance_matrix();

    verifyEqual(testCase, D, dtwc.compute_distance_matrix(X), 'AbsTol', 1e-12);
    verifyEqual(testCase, D, D.');
    onebatch = dtwc.cluster(X, 2, 'Method', 'onebatch');
    verifyEqual(testCase, onebatch.distance_matrix(), D);

    outdir = [tempname '_dm'];
    cleanupDir = onCleanup(@() remove_directory(outdir));
    res.save(outdir);
    saved = readmatrix(fullfile(outdir, 'dataset_distance_matrix.csv'), ...
                       'Delimiter', ',', 'NumHeaderLines', 0);
    verifyEqual(testCase, D, saved);
end

% =========================================================================
%  Files: the same file read the same way in every language (Volkan 10-02)
% =========================================================================

function test_parquet_reads_as_cpp_reads(testCase)
%   The MEX links no Arrow, so MATLAB reads Parquet with its own parquetread and
%   takes what the C++ reader takes: a list column is one series per row, named
%   series_<i>. These are the series pyarrow and the C++ reader read from the
%   tracked fixture (tests/python/test_io.py reads it too).
    here = fileparts(mfilename('fullpath'));
    data = dtwc.load(fullfile(here, '..', 'fixtures', 'fast_clara_streaming_8x4.parquet'));
    [series, names] = data.as_series();
    verifyEqual(testCase, series, {[0 0.1 0 0.2], [0.2 0.1 0.3 0.2], [-0.1 0 0.1 0], ...
        [0.3 0.2 0.4 0.3], [10 10.2 9.9 10.1], [9.8 10 10.1 9.9], [10.3 10.1 10.4 10.2], ...
        [9.7 9.9 9.8 10]});
    verifyEqual(testCase, names, compose('series_%d', 0:7));
    verifyEqual(testCase, data.Name, 'fast_clara_streaming_8x4');
    err = capture_error(@() dtwc.cluster([tempname '.parquet'], 2));   % no such file
    verifyEqual(testCase, err.identifier, 'dtwc:ioError');
end

function test_parquet_layouts_read_as_cpp_and_python_read_them(testCase)
%   One file per layout of the Parquet column rule (tests/data/reader/make_parquet_fixtures.py):
%   the series and names tests/unit/test_io_readers.cpp (C++) and tests/python/test_io.py
%   expect. Rows of Float32/Float64 columns are named by the string id, which SkipCols drops;
%   a list column's rows by its string column, a missing name as series_<i>; one float column
%   is one series, named by its file; pandas' unnamed index is no sample.
    fx = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'reader');
    cases = {
        'parquet_rows.parquet', 0, 0, {[0 0.5 0.25], [1 1.5 1.25], [10 10.5 10.25]}, {'a', 'b', 'c'}
        'parquet_rows.parquet', 1, 1, {[1 1.5 1.25], [10 10.5 10.25]}, {'series_0', 'series_1'}
        'parquet_list.parquet', 0, 0, {[0 0.5], [2.5 1 0.25], [9 9.5]}, {'x', 'series_1', 'z'}
        'parquet_one_column.parquet', 0, 0, {[3 1 4 1.5]}, {'parquet_one_column'}
        'parquet_index.parquet', 0, 0, {[0 0.5], [1 1.5]}, {'series_0', 'series_1'}};
    for c = 1:size(cases, 1)
        [file, skipCols, skipRows, series, names] = cases{c, :};
        data = dtwc.load(fullfile(fx, file), 'SkipCols', skipCols, 'SkipRows', skipRows);
        [got, gotNames] = data.as_series();
        verifyEqual(testCase, got, series, file);
        verifyEqual(testCase, gotNames, names, file);
    end
end

function test_arrow_ipc_fixtures_read_as_cpp_and_python_read_them(testCase)
%   Each Arrow IPC fixture (tests/data/reader/make_ipc_fixtures.py), read in place by the MEX's C++
%   reader, or decoded if compressed (LZ4, ZSTD; the uncompressed twin's series and names): the series
%   and names tests/unit/io/test_arrow_ipc.cpp (C++) and tests/python/test_io.py expect, in either
%   precision; each bad one raises their error.
    fx = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'reader');
    three = {[0 0.5 0.25], [1.5 2], 3};
    batches = {[0 1], 2, 3, [4 5], 6, [7 8 9]};
    batchNames = {'a', 'b', 'series_2', 'd', 'series_4', 'f'};
    cases = {
        'ipc_list.arrow', three, {'a', 'series_1', 'c'}
        'ipc_large_list.arrow', three, {'a', 'series_1', 'c'}
        'ipc_float32.arrow', three, {'x', 'y', 'z'}
        'ipc_no_name.arrow', three, {'series_0', 'series_1', 'series_2'}
        'ipc_ndim2.arrow', {[0 1 2 3], [4 5]}, {'series_0', 'series_1'}
        'ipc_batches.arrow', batches, batchNames
        'ipc_stream.arrow', three, {'a', 'series_1', 'c'}
        'ipc_lz4.arrow', three, {'series_0', 'series_1', 'series_2'}
        'ipc_zstd.arrow', three, {'series_0', 'series_1', 'series_2'}
        'ipc_lz4_batches.arrow', batches, batchNames
        'ipc_zstd_batches.arrow', batches, batchNames};
    for c = 1:size(cases, 1)
        [file, series, names] = cases{c, :};
        [got, gotNames] = as_series(dtwc.load(fullfile(fx, file)));
        verifyEqual(testCase, got, series, file);
        verifyEqual(testCase, gotNames, names, file);
        narrow = as_series(dtwc.load(fullfile(fx, file), 'Dtype', 'float32'));
        verifyEqual(testCase, narrow, cellfun(@single, series, 'UniformOutput', false), file);
    end
    bad = {
        'feather_v1.feather', 'dtwc:ioError', 'a Feather version 1 file (magic FEA1), which is not Arrow IPC'
        'ipc_scalar_data.arrow', 'dtwc:ioError', ...
            'the ''data'' column must be a List or LargeList of Float32/Float64, got double.'
        'ipc_int64_names.arrow', 'dtwc:ioError', 'the ''name'' column must be Utf8 or LargeUtf8, got int64.'
        'ipc_ndim_2x.arrow', 'dtwc:ioError', 'schema metadata ''ndim'' must be a positive integer, got ''2x''.'
        'ipc_dictionary.arrow', 'dtwc:ioError', 'Schema message field with DictionaryEncoding not supported'
        'ipc_null_series.arrow', 'dtwc:invalidArgument', 'null series at row 1 (drop or fill nulls'
        'ipc_null_value.arrow', 'dtwc:invalidArgument', 'null value inside series at row 1 (drop or fill nulls'};
    for c = 1:size(bad, 1)
        [file, identifier, says] = bad{c, :};
        err = capture_error(@() as_series(dtwc.load(fullfile(fx, file))));
        verifyEqual(testCase, err.identifier, identifier, file);
        verifySubstring(testCase, err.message, says, file);
    end
end

function test_float32_load_clusters_as_todays_float32_route(testCase)
%   dtwc.load(..., 'Dtype', 'float32') reads single series, each value the double
%   read rounded, and clusters as today's float32 route does: the double read
%   rounded and stored as float32 (dtwc_cl --dtype float32; here Problem.set_data's
%   dtype), and not as the double run does.
    cwdCleanup = scratch_working_directory(); %#ok<NASGU>
    X = 1000 * floor((0:11)' / 4) + 100 * sin((1:12)' * (1:30) / 7);   % three groups
    file = fullfile(pwd, 'series.csv');
    fid = fopen(file, 'w');
    fprintf(fid, [repmat('%.17g,', 1, 29) '%.17g\n'], X.');
    fclose(fid);

    data = dtwc.load(file, 'Dtype', 'f32');
    verifyEqual(testCase, data.Dtype, 'float32');
    series = data.as_series();
    doubles = dtwc.load(file);
    [read, names] = doubles.as_series();
    verifyEqual(testCase, series, cellfun(@single, read, 'UniformOutput', false));

    res = dtwc.cluster(file, 3, 'Method', 'pam', 'Dtype', 'float32');
    oracle = dtwc.Problem('oracle');
    oracle.set_data(read, names, 1, 'float32');
    expected = dtwc.fast_pam(oracle, 3);
    verifyEqual(testCase, res.labels, expected.labels);
    verifyEqual(testCase, res.medoids, expected.medoid_indices);
    verifyEqual(testCase, res.cost, expected.total_cost);
    verifyNotEqual(testCase, res.cost, dtwc.cluster(file, 3, 'Method', 'pam').cost, ...
        'the float32 run computed as the double one');
end

% =========================================================================
%  dtwc.cluster runs dtwc::run, as dtwc_cl and Python do; dtwc.Result wraps
%  the run's dtwc::Result
% =========================================================================

function test_report_is_the_run_report_and_no_report_makes_none(testCase)
%   The Result carries the run report dtwc::run writes (C++ Result::report(),
%   dtwc_cl's <name>_report.txt), which save writes last beside the result
%   files; NoReport true makes none, as dtwc_cl --no-report does.
    X = testCase.TestData.X;
    outdir = [tempname '_report'];
    cleanupDir = onCleanup(@() remove_directory(outdir));
    res = dtwc.cluster(X, 2, 'Name', 'r');
    verifyClass(testCase, res.report, 'char');
    verifyTrue(testCase, startsWith(res.report, 'DTWC++ run report'), 'report is not the run report');
    verifyEqual(testCase, res.method, 'pam');
    verifyTrue(testCase, isnumeric(res.iterations) && isscalar(res.iterations) && res.iterations >= 0);
    verifyTrue(testCase, islogical(res.converged) && isscalar(res.converged));
    res.save(fullfile(outdir, 'on'));
    written = fileread(fullfile(outdir, 'on', 'r_report.txt'));
    % C++ writes its files in text mode: CRLF line ends on Windows, as dtwc_cl's.
    verifyEqual(testCase, strrep(written, sprintf('\r\n'), newline), res.report);

    silent = dtwc.cluster(X, 2, 'Name', 'r', 'NoReport', true);
    verifyClass(testCase, silent.report, 'char');
    verifyEmpty(testCase, silent.report);
    silent.save(fullfile(outdir, 'off'));
    verifyEqual(testCase, files_in(fullfile(outdir, 'off')), ...
        {'r_distance_matrix.csv', 'r_labels.csv', 'r_medoids.csv', 'r_silhouettes.csv'});
    verifyEqual(testCase, silent.labels, res.labels);
end

function test_a_float32_matrix_comes_back_single(testCase)
%   Under MatrixDtype 'float32' the run stores each distance as a float and
%   distance_matrix returns it at that width, single, whether the method filled
%   the matrix (pam) or the request fills it (clara): the float64 matrix rounded.
    X = testCase.TestData.Xbig;
    wide = dtwc.cluster(X, 3, 'Method', 'pam').distance_matrix();
    verifyClass(testCase, wide, 'double');
    for m = {'pam', 'clara'}
        narrow = dtwc.cluster(X, 3, 'Method', m{1}, 'MatrixDtype', 'float32').distance_matrix();
        verifyClass(testCase, narrow, 'single', m{1});
        verifyEqual(testCase, narrow, single(wide), m{1});
    end
end

function test_parquet_through_parquetread_clusters_as_its_csv_twin(testCase)
%   The MEX links no Arrow: parquetread reads a Parquet file and its series reach
%   dtwc::run in memory, where C++ reads the CSV twin itself. clara_256.csv's
%   256 series, written by parquetwrite as four Float64 columns (a series a row),
%   cluster alike.
    csv = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'reader', 'clara_256.csv');
    rows = readmatrix(csv, 'Delimiter', ',', 'NumHeaderLines', 0, 'FileType', 'text');
    verifySize(testCase, rows, [256 4]);
    file = [tempname '.parquet'];
    parquetwrite(file, array2table(rows));
    cleanupFile = onCleanup(@() delete(file));
    fromParquet = dtwc.cluster(file, 3, 'Method', 'pam');
    fromCsv = dtwc.cluster(csv, 3, 'Method', 'pam');
    verifyEqual(testCase, fromParquet.labels, fromCsv.labels);
    verifyEqual(testCase, fromParquet.medoids, fromCsv.medoids);
    verifyEqual(testCase, fromParquet.cost, fromCsv.cost);
end

function test_an_arrow_ipc_file_streams_under_ram_limit(testCase)
%   clara_256_lz4.arrow under an explicit RamLimit streams through FastCLARA and
%   gives the in-RAM run's labels, medoids and cost. The run's memory plan counts
%   the threads' reserve and the decoders' scratch, so the limit that streams it
%   moves with the threads: 300000 bytes on 2 to 24 threads, 180000 on one, with
%   llfio and without (dtwc_cl -v, 2026-11-04). Its Problem holds no series:
%   score and distance_matrix raise dtwc:invalidArgument naming the stream, and
%   save writes the in-RAM run's labels and medoids files, byte for byte (the
%   reader's names), then the report, and nothing else.
    file = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'reader', 'clara_256_lz4.arrow');
    keys = {'Method', 'clara', 'SampleSize', 8, 'NSamples', 2, 'Seed', 42, 'Name', 't'};
    limit = 300000;
    if dtwc.test.parallelisation().max_threads == 1
        limit = 180000;
    end
    ram = dtwc.cluster(file, 3, keys{:});
    streamed = dtwc.cluster(file, 3, keys{:}, 'RamLimit', limit);
    verifyEqual(testCase, streamed.labels, ram.labels);
    verifyEqual(testCase, streamed.medoids, ram.medoids);
    verifyEqual(testCase, streamed.cost, ram.cost);
    verifyNumElements(testCase, streamed.labels, 256);
    verifyNotEmpty(testCase, ram.distance_matrix());
    for call = {@() streamed.score('silhouette'), @() streamed.distance_matrix(), @() streamed.plot()}
        err = capture_error(call{1});
        verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
        verifySubstring(testCase, err.message, 'the run streamed its 256 series');
    end
    outdir = [tempname '_stream'];
    cleanupDir = onCleanup(@() remove_directory(outdir));
    ram.save(fullfile(outdir, 'ram'));
    streamed.save(fullfile(outdir, 'streamed'));
    verifyEqual(testCase, files_in(fullfile(outdir, 'streamed')), {'t_labels.csv', 't_medoids.csv', 't_report.txt'});
    for table = {'t_labels.csv', 't_medoids.csv'}
        verifyEqual(testCase, file_bytes(fullfile(outdir, 'streamed', table{1})), ...
                    file_bytes(fullfile(outdir, 'ram', table{1})), table{1});
    end
    verifyNotEmpty(testCase, streamed.report);
end

function test_a_bad_value_reads_alike_for_every_input(testCase)
%   C++ checks every key (dtwc::apply) before any series is read, whatever the
%   input: a path C++ reads, a Parquet file parquetread would read, a file that
%   does not exist and series in memory are refused in the same words, apply's,
%   which name the setting (dtwc::run's own check would name dtwc_cl's flags).
    X = testCase.TestData.X;
    csv = [tempname '.csv'];
    writematrix(X, csv);
    cleanupFile = onCleanup(@() delete(csv));
    sources = {X, csv, [tempname '.csv'], [tempname '.parquet']};
    for bad = {{0}, {-1}, {2, 'NInit', 0}, {2, 'MaxIter', 0}, {2, 'Band', -5}}
        args = bad{1};
        words = '';
        for s = 1:numel(sources)
            err = capture_error(@() dtwc.cluster(sources{s}, args{:}));
            verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument', sprintf('source %d', s));
            if s == 1
                words = err.message;
                verifyTrue(testCase, startsWith(words, 'Problem::set_'), words);
            else
                verifyEqual(testCase, err.message, words, sprintf('source %d', s));
            end
        end
    end
end

function test_a_run_writes_no_file_until_it_is_saved(testCase)
%   dtwc.cluster runs dtwc::run with no output directory (Config::output=""
%   by default): series in memory, a
%   path C++ reads and a Parquet file parquetread reads leave the working directory
%   as it was, and Result.save writes the files.
    cwdCleanup = scratch_working_directory(); %#ok<NASGU>
    csv = fullfile(pwd, 'series.csv');
    writematrix(testCase.TestData.X, csv);
    parquet = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'reader', 'parquet_rows.parquet');
    for source = {testCase.TestData.X, csv, parquet}
        dtwc.cluster(source{1}, 2);
    end
    verifyEqual(testCase, files_below(pwd), {'series.csv'}, 'dtwc.cluster wrote files');
end

function test_the_names_of_a_datasets_series_reach_the_saved_files(testCase)
%   Series in memory (Parquet's, which parquetread reads) go to dtwc::run with the
%   names their Dataset gives them, and Result.save writes those, as C++ does for a
%   path it reads: the ids of parquet_rows.parquet, a, b and c, not 0, 1 and 2.
    file = fullfile(fileparts(mfilename('fullpath')), '..', 'data', 'reader', 'parquet_rows.parquet');
    outdir = [tempname '_names'];
    cleanupDir = onCleanup(@() remove_directory(outdir));
    dtwc.cluster(file, 2).save(outdir);
    written = strrep(fileread(fullfile(outdir, 'parquet_rows_labels.csv')), sprintf('\r\n'), newline);
    verifyEqual(testCase, extractBefore(splitlines(strtrim(written)), ','), {'name'; 'a'; 'b'; 'c'});
end

% =========================================================================
%  Drift 2: device is a per-call override, never a global mutation
% =========================================================================

function test_per_call_device_is_validated_and_does_not_leak(testCase)
    dtwc.device('cpu');
    verifyError(testCase, ...
        @() dtwc.cluster(testCase.TestData.X, 2, 'Device', 'not_a_device'), ...
        'dtwc:deviceError');
    verifyEqual(testCase, dtwc.device(), 'cpu');

    res = dtwc.cluster(testCase.TestData.X, 2, 'Device', 'cpu');
    verifyEqual(testCase, res.device, 'cpu');
    verifyEqual(testCase, dtwc.device(), 'cpu');
end

% =========================================================================
%  Drift 9: Problem::checkpoint is bindable from MATLAB
% =========================================================================

function test_checkpoint_options_round_trip(testCase)
    prob = dtwc.Problem('ckpt_roundtrip');
    opts = dtwc.CheckpointOptions('Directory', tempname, ...
                                  'SaveInterval', 7, 'Enabled', true);
    prob.set_checkpoint(opts);
    verifyEqual(testCase, prob.get_checkpoint(), opts);

    defaults = dtwc.CheckpointOptions();
    prob.set_checkpoint(defaults);
    verifyEqual(testCase, prob.get_checkpoint(), defaults);
end

function test_checkpoint_options_snake_case_keys_are_rejected(testCase)
    err = capture_error(@() dtwc.CheckpointOptions('save_interval', 7));
    verifyNotEmpty(testCase, err.message, 'the snake_case key must no longer be accepted');
end

function test_checkpoint_mid_fill_publishes_and_resumes(testCase)
%   fill_distance_matrix() consumes Problem::checkpoint. The
%   checkpoint is the one file <directory>/<name>.dtwm, saved after every
%   save_interval rows and complete after a complete fill.
    X = [0 0 0 0; 0 1 0 1; 20 20 20 20; 20 21 20 21];
    ckdir = [tempname '_ck'];
    cleanupDir = onCleanup(@() remove_directory(ckdir));

    prob = problem_with(X, 'ckpt_midfill');
    prob.set_checkpoint(dtwc.CheckpointOptions( ...
        'Directory', ckdir, 'SaveInterval', 1, 'Enabled', true));
    prob.fill_distance_matrix();

    files = dir(ckdir);
    files = {files(~[files.isdir]).name};
    verifyEqual(testCase, files, {'ckpt_midfill.dtwm'}, ...
        'an enabled mid-fill checkpoint is the one <name>.dtwm file, nothing else');

    fresh = problem_with(X, 'ckpt_midfill');
    verifyTrue(testCase, dtwc.load_checkpoint(fresh, ckdir));
    verifyTrue(testCase, fresh.is_distance_matrix_filled(), ...
        'a completed fill must leave a complete checkpoint');
    verifyEqual(testCase, fresh.distance_matrix(), prob.distance_matrix());
end

function test_checkpoint_invalid_settings_surface_cpp_messages(testCase)
    X = testCase.TestData.X;

    zero_interval = problem_with(X, 'ckpt_zero');
    zero_interval.set_checkpoint(dtwc.CheckpointOptions( ...
        'Directory', tempname, 'SaveInterval', 0, 'Enabled', true));
    err = capture_error(@() zero_interval.fill_distance_matrix());
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ['Problem::fill_distance_matrix: ' ...
        'checkpoint.save_interval must be at least 1 row when ' ...
        'checkpoint.enabled; got 0.']);

    no_dir = problem_with(X, 'ckpt_nodir');
    no_dir.set_checkpoint(dtwc.CheckpointOptions( ...
        'Directory', '', 'SaveInterval', 1, 'Enabled', true));
    err = capture_error(@() no_dir.fill_distance_matrix());
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ['Problem::fill_distance_matrix: ' ...
        'checkpoint.enabled requires a non-empty checkpoint.directory.']);
end

% =========================================================================
%  Drift 10: save_checkpoint / load_checkpoint carry the metric
% =========================================================================

function test_checkpoint_metric_is_part_of_the_identity(testCase)
%   Drift 10: a SquaredL2 matrix was stamped and reloaded as L1. The metric is
%   the Problem's own, as C++ save_checkpoint(prob, path) and dtwc_cl take it.
    X = testCase.TestData.X;
    ckdir = [tempname '_ckm'];
    cleanupDir = onCleanup(@() remove_directory(ckdir));

    own = problem_with(X, 'ckpt_metric_own');
    own.set_distance('Metric', 'squared_euclidean');
    own.fill_distance_matrix();
    dtwc.save_checkpoint(own, ckdir);
    own_fresh = problem_with(X, 'ckpt_metric_own');
    own_fresh.set_distance('Metric', 'squared_euclidean');
    verifyTrue(testCase, dtwc.load_checkpoint(own_fresh, ckdir));
    verifyError(testCase, @() dtwc.load_checkpoint(problem_with(X, 'ckpt_metric_own'), ckdir), ...
        'dtwc:invalidArgument', 'an L1 Problem must refuse the SquaredL2 checkpoint it did not name');
end

function test_checkpoint_absent_file_is_false_not_an_error(testCase)
%   C++ load_checkpoint returns false, with the Problem unchanged, only when
%   there is no such file; every other failure is an exception.
    prob = problem_with(testCase.TestData.X, 'ckpt_absent');
    verifyFalse(testCase, dtwc.load_checkpoint(prob, [tempname '_absent']));
    verifyFalse(testCase, prob.is_distance_matrix_filled());
end

function test_checkpoint_unknown_field_is_rejected(testCase)
%   Problem_set_checkpoint rejects unknown struct fields with dtwc:invalidArgument.
    prob = dtwc.Problem('ckpt_unknown');
    err = capture_error(@() prob.set_checkpoint(struct('bogus_field', true)));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifySubstring(testCase, err.message, 'unknown checkpoint option ''bogus_field''');
end

function test_undefined_score_emits_typed_identifier(testCase)
%   dtwc::UndefinedScore maps to dtwc:undefinedScore (preceding dtwc:invalidArgument).
    X = testCase.TestData.X;
    res = dtwc.cluster(X, 1, 'Method', 'pam');
    verifyError(testCase, @() res.score('silhouette'), 'dtwc:undefinedScore');
    verifyError(testCase, @() res.score('davies_bouldin'), 'dtwc:undefinedScore');
    verifyError(testCase, @() res.score('dunn'), 'dtwc:undefinedScore');
    verifyError(testCase, @() res.score('calinski_harabasz'), 'dtwc:undefinedScore');

    prob = problem_with(X, 'undef_score');
    dtwc.fast_pam(prob, 1);
    verifyError(testCase, @() dtwc.silhouette(prob), 'dtwc:undefinedScore');
    verifyError(testCase, @() dtwc.davies_bouldin(prob), 'dtwc:undefinedScore');
    verifyError(testCase, @() dtwc.dunn(prob), 'dtwc:undefinedScore');
    verifyError(testCase, @() dtwc.calinski_harabasz(prob), 'dtwc:undefinedScore');
end

% -------------------------------------------------------------------------
%  Local helpers
% -------------------------------------------------------------------------

function ok = mip_backend_available()
%MIP_BACKEND_AVAILABLE True when an exact MIP solver is compiled into the MEX.
%   Same probe as tests/matlab/test_cluster_mip.m: the exact backend throws
%   when neither HiGHS nor Gurobi is compiled in.
    ok = true;
    try
        p = dtwc.Problem('mip_probe');
        p.set_data([0 0; 1 1]);
        p.set_n_clusters(1);
        p.set_method('mip');
        p.cluster();
    catch
        ok = false;
    end
end

function err = capture_error(fn)
    err = [];
    try
        fn();
    catch caught
        err = caught;
    end
    assert(~isempty(err), 'expected an error, none was raised');
end

function names = files_in(d)
%FILES_IN The names of the files in folder D, sorted.
    listing = dir(d);
    names = sort({listing(~[listing.isdir]).name});
end

function names = files_below(d)
%FILES_BELOW The names of the files in folder D and every folder under it, sorted.
    listing = dir(fullfile(d, '**', '*'));
    names = sort({listing(~[listing.isdir]).name});
end

function bytes = file_bytes(path)
    f = fopen(path, 'r');
    bytes = fread(f, Inf, '*uint8');
    fclose(f);
end

function cleaner = scratch_working_directory()
%SCRATCH_WORKING_DIRECTORY cd into a fresh temp directory for the caller's life.
%   Restored and removed by the returned onCleanup.
    previous = pwd;
    scratch = [tempname '_dtwc_cwd'];
    mkdir(scratch);
    cd(scratch);
    cleaner = onCleanup(@() restore_working_directory(previous, scratch));
end

function restore_working_directory(previous, scratch)
    cd(previous);
    remove_directory(scratch);
end

function remove_directory(d)
    if exist(d, 'dir')
        rmdir(d, 's');
    end
end
