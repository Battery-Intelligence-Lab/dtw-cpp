function tests = test_contract_parity
%TEST_CONTRACT_PARITY MATLAB contract tests for the Tier-1 and Tier-2 API.
%
%   Exercises Tier-1 device/load/cluster/Result, DTWClustering, Tier-2 Problem
%   setters and accessors, and MEX argument/device validation.
%
%   Run with: results = runtests('test_contract_parity');

%> @file test_contract_parity.m
%> @brief MATLAB contract tests for the Tier-1 and Tier-2 API.
%> @author Volkan Kumtepeli
%> @date 07 Jul 2026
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
            'SKIPPING dtwc contract-parity tests.\n' ...
            'Reason: compiled gateway ''dtwc_mex'' not found on the MATLAB path.\n' ...
            'Build with: cmake -B build -DDTWC_BUILD_MATLAB=ON && cmake --build build\n' ...
            'then addpath(build bin) and addpath(''bindings/matlab'').\n' bar]);
    end
    rng(42);
    % Two obvious clusters (rows = series), even length so ndim=2 is valid.
    testCase.TestData.X = [ones(3, 8); 10 * ones(3, 8)] + 0.01 * randn(6, 8);
    testCase.TestData.k = 2;
    % Deterministic global device for every test.
    if testCase.TestData.mex_available
        dtwc.device('cpu');
    end
end

function setup(testCase)
    assumeTrue(testCase, testCase.TestData.mex_available, ...
        'dtwc_mex MEX unavailable - skipping (see loud warning above).');
end

function prob = make_filled_problem(testCase)
%MAKE_FILLED_PROBLEM Helper: a Problem with data + filled distance matrix + a fit.
    prob = dtwc.Problem('parity');
    prob.set_data(testCase.TestData.X);
    prob.fill_distance_matrix();
    dtwc.fast_pam(prob, testCase.TestData.k);   % writes labels/medoids back
end

% =========================================================================
%  Tier 1
% =========================================================================

function test_version_matches_ssot(testCase)
%   The MEX reports the repository's VERSION file.
    repoRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    expected = strtrim(fileread(fullfile(repoRoot, 'VERSION')));
    verifyEqual(testCase, dtwc_mex('version'), expected);
end

function test_diagnostics_return_the_cpp_report_fields(testCase)
%   The MEX copies each C++ report into a struct by hand; what the fields say
%   is tests/unit/test_test_api.cpp's.
    verifyEqual(testCase, ...
        {sort(fieldnames(dtwc.test.parallelisation())'), sort(fieldnames(dtwc.test.gpu())')}, ...
        {sort({'available', 'max_threads', 'threads_engaged', 'pass', 'reason'}), ...
         sort({'available', 'backend', 'device_name', 'validated', 'pass', 'reason', 'hybrid', 'hybrid_reason'})});
end

function test_tier1_load_matrix_and_options(testCase)
%   dtwc.load -> dtwc.Dataset (lazy handle, no I/O for a matrix source).
    ds = dtwc.load(testCase.TestData.X, 'SkipCols', 0, 'Delimiter', '', 'Name', 'ptest');
    verifyClass(testCase, ds, 'dtwc.Dataset');
    verifyEqual(testCase, ds.Name, 'ptest');
end

function test_tier1_load_skip_rows(testCase)
%   skip_rows: header LINES for a path, leading SERIES for a matrix.
    ds = dtwc.load(testCase.TestData.X, 'SkipRows', 2);
    verifyEqual(testCase, ds.SkipRows, 2);

    % The path is read by C++ inside dtwc.cluster: two header lines and the id
    % column are dropped, leaving the four series below (cost 0.2 pins values).
    f = [tempname '.csv'];
    fid = fopen(f, 'w');
    fprintf(fid, 'id,t0,t1\nunit,s,s\na,0,0\nb,0.1,0\nc,10,11\nd,10,10.9\n');
    fclose(fid);
    c = onCleanup(@() delete(f));
    hdr = dtwc.load(f, 'SkipCols', 1, 'SkipRows', 2, 'Delimiter', ',');
    fromFile = dtwc.cluster(hdr, 2);
    fromMemory = dtwc.cluster([0 0; 0.1 0; 10 11; 10 10.9], 2);
    verifyEqual(testCase, fromFile.labels, fromMemory.labels);
    verifyEqual(testCase, fromFile.cost, fromMemory.cost, 'AbsTol', 1e-12);
    verifyEqual(testCase, fromFile.cost, 0.2, 'AbsTol', 1e-12);
end

function test_tier1_load_negative_skip_rows_rejected(testCase)
%   SkipRows is checked exactly as SkipCols is, where the handle is made,
%   before any file is read; the C++ reader behind the MEX refuses it too, in
%   its own words, before it opens the file.
    for key = {'SkipCols', 'SkipRows'}
        err = capture_error(@() dtwc.load(testCase.TestData.X, key{1}, -1));
        verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
        verifyEqual(testCase, err.message, sprintf('load: %s must be a non-negative integer.', key{1}));
    end
    err = capture_error(@() dtwc_mex('read_data', 'unread.csv', 0, -1, ''));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ['--skip-rows and --skip-cols (skip_rows, skip_cols) count leading ' ...
        'rows and columns and must be non-negative, got -1 and 0.']);
end

function test_tier1_cluster_returns_result(testCase)
%   dtwc.cluster -> dtwc.Result (Tier-1 pam path).
    res = dtwc.cluster(testCase.TestData.X, testCase.TestData.k, ...
                       'Method', 'pam', 'Band', -1, 'MaxIter', 50);
    verifyClass(testCase, res, 'dtwc.Result');
    verifyNumElements(testCase, res.labels, 6);
    verifyNumElements(testCase, res.medoids, 2);
    verifyGreaterThanOrEqual(testCase, res.cost, 0);
    verifyEqual(testCase, res.device, 'cpu');
end

function test_tier1_default_seed_matches_cpp_and_python(testCase)
%   Ambiguous waveforms expose 29-vs-42 initialization/local-optimum differences.
    X = (0:7)' + [0 0.01 -0.02 0.03];
    verifyEqual(testCase, dtwc.default_random_seed(), 42);

    tier1 = dtwc.cluster(X, 3, 'Method', 'pam');

    prob42 = dtwc.Problem('seed42');
    prob42.set_data(X);
    seeded42 = dtwc.fast_pam(prob42, 3, 'Seed', 42);

    prob29 = dtwc.Problem('seed29');
    prob29.set_data(X);
    seeded29 = dtwc.fast_pam(prob29, 3, 'Seed', 29);

    verifyEqual(testCase, seeded42.medoid_indices, [7 3 6]);
    verifyEqual(testCase, seeded42.labels, [2 2 2 2 3 3 1 1]);
    verifyEqual(testCase, seeded42.total_cost, 24);
    verifyEqual(testCase, seeded29.medoid_indices, [5 2 8]);
    verifyEqual(testCase, seeded29.labels, [2 2 2 1 1 1 3 3]);
    verifyEqual(testCase, seeded29.total_cost, 20);

    verifyEqual(testCase, tier1.medoids, seeded42.medoid_indices);
    verifyEqual(testCase, tier1.labels, seeded42.labels);
    verifyEqual(testCase, tier1.cost, seeded42.total_cost);
    verifyNotEqual(testCase, tier1.medoids, seeded29.medoid_indices);
end

function test_dtwclustering_restarts_use_distinct_local_seeds(testCase)
%   NInit=2 must try seeds 42 and 43; repeating 42 makes the second run useless.
    X = (0:7)' + [0 0.01 -0.02 0.03];
    one = dtwc.DTWClustering('NClusters', 3, 'NInit', 1);
    one = one.fit(X);
    two = dtwc.DTWClustering('NClusters', 3, 'NInit', 2);
    two = two.fit(X);
    verifyEqual(testCase, one.Inertia, 24);
    verifyEqual(testCase, two.Inertia, 20);
    verifyLessThan(testCase, two.Inertia, one.Inertia);
end

function test_dtwclustering_metric_routes_match_exhaustive_oracle(testCase)
%   DTWClustering.fit/fit_predict must execute the requested metric.
%   The diagonal is uniquely optimal for each length-two pair because every
%   added off-diagonal local cost is strictly positive.
    X = [0 1; 3 8; 5 2; 6 4];
    D_l1 = [0 10 6 9; 10 0 8 7; 6 8 0 3; 9 7 3 0];
    D_squared = [0 58 26 45; 58 0 40 25; ...
                 26 40 0 5; 45 25 5 0];

    dtwc.device('cpu');
    routed_l1 = routed_matrix(X, 'l1');
    routed_squared = routed_matrix(X, 'squared_euclidean');
    assertEqual(testCase, routed_l1, D_l1);
    assertEqual(testCase, routed_squared, D_squared);

    l1_problem = dtwc.Problem('l1_oracle');
    l1_problem.set_data(X);
    l1_problem.set_distance_matrix(D_l1);
    l1_result = dtwc.fast_pam(l1_problem, 2, 'MaxIter', 100, 'Seed', 42);
    % Seed 42 ends in the swap-local optimum {4, 1}: no single swap of it is
    % cheaper than 10. The global optimum {3, 2}, cost 9, is what seed 43 finds,
    % and what the NInit = 2 estimator below reports.
    assertEqual(testCase, l1_result.labels, [2 1 1 1]);
    assertEqual(testCase, l1_result.medoid_indices, [4 1]);
    assertEqual(testCase, l1_result.total_cost, 10);
    assertEqual(testCase, l1_result.iterations, 1);
    assertTrue(testCase, l1_result.converged);

    squared_problem = dtwc.Problem('squared_oracle');
    squared_problem.set_data(X);
    squared_problem.set_distance_matrix(D_squared);
    squared_result = dtwc.fast_pam(squared_problem, 2, ...
                                   'MaxIter', 100, 'Seed', 42);
    assertEqual(testCase, squared_result.labels, [2 1 1 1]);
    assertEqual(testCase, squared_result.medoid_indices, [4 1]);
    assertEqual(testCase, squared_result.total_cost, 30);
    assertEqual(testCase, squared_result.iterations, 1);
    assertTrue(testCase, squared_result.converged);

    l1_estimator = dtwc.DTWClustering( ...
        'NClusters', 2, 'Metric', 'l1', 'Device', 'cpu', 'NInit', 2);
    l1_estimator = l1_estimator.fit(X);
    assertEqual(testCase, l1_estimator.Labels, [1 2 1 1]);
    assertEqual(testCase, l1_estimator.MedoidIndices, [3 2]);
    assertEqual(testCase, l1_estimator.Inertia, 9);

    squared_estimator = dtwc.DTWClustering( ...
        'NClusters', 2, 'Metric', 'squared_euclidean', ...
        'Device', 'cpu', 'NInit', 2);
    squared_estimator = squared_estimator.fit(X);
    assertEqual(testCase, squared_estimator.Labels, [2 1 1 1]);
    assertEqual(testCase, squared_estimator.MedoidIndices, [4 1]);
    assertEqual(testCase, squared_estimator.Inertia, 30);

    uppercase_estimator = dtwc.DTWClustering( ...
        'NClusters', 2, 'Metric', 'SQUARED_EUCLIDEAN', ...
        'Device', 'cpu', 'NInit', 2);
    uppercase_labels = uppercase_estimator.fit_predict(X);
    assertEqual(testCase, uppercase_labels, [2 1 1 1]);
end

function test_dtwclustering_metric_validation_precedes_effects(testCase)
%   Invalid metric/cross-product requests fail before data/device work.
    X = [0 1; 3 8; 5 2; 6 4];
    dtwc.device('cpu');

    unknown = dtwc.DTWClustering( ...
        'NClusters', 2, 'Metric', 'not_a_metric', ...
        'Device', 'not_a_device', 'NInit', 2);
    unknown_error = capture_error(@() unknown.fit(zeros(0, 2)));
    assertEqual(testCase, unknown_error.identifier, 'dtwc:invalidArgument');
    assertEqual(testCase, unknown_error.message, ...
        'unknown metric ''not_a_metric''. Valid: l1, euclidean, squared_euclidean.');
    assertEqual(testCase, dtwc.device(), 'cpu');

    bad_variant = dtwc.DTWClustering( ...
        'NClusters', 2, 'Metric', 'squared_euclidean', ...
        'Device', 'cpu', 'NInit', 2);
    bad_variant.Variant = 'wdtw';
    variant_error = capture_error(@() bad_variant.fit(X));
    assertEqual(testCase, variant_error.identifier, 'dtwc:invalidArgument');

    bad_missing = dtwc.DTWClustering( ...
        'NClusters', 2, 'Variant', 'ddtw', 'Device', 'cpu', 'NInit', 2);
    bad_missing.MissingStrategy = 'zero_cost';
    missing_error = capture_error(@() bad_missing.fit(X));
    assertEqual(testCase, missing_error.identifier, 'dtwc:invalidArgument');

    % MaxIter = 0 would report the initial medoids' cost as the clustering's.
    zero_error = capture_error(@() dtwc.DTWClustering('NClusters', 2, 'MaxIter', 0).fit(X));
    assertEqual(testCase, zero_error.identifier, 'dtwc:invalidArgument');
    verifySubstring(testCase, zero_error.message, 'max_iter must be at least 1');
end

function test_dtwclustering_computes_every_metric_cpp_computes(testCase)
%   DDTW and the missing-data strategies take a metric in C++, so the fitted
%   cost is the sum of each series' dtwc.distance.dtw to its medoid.
    cases = {
        {'Variant', 'ddtw', 'Metric', 'squared_euclidean'}, ...
            [0 1 3 6; 0 1 2 4; 5 5 6 6; 5 6 6 7]
        {'MissingStrategy', 'zero_cost', 'Metric', 'squared_euclidean'}, ...
            [0 NaN 1 0; 0 1 1 0; 9 9 NaN 8; 9 8 8 8]
    };
    for i = 1:size(cases, 1)
        [settings, X] = cases{i, :};
        c = dtwc.DTWClustering('NClusters', 2, 'Device', 'cpu', settings{:}).fit(X);
        cost = 0;
        for s = 1:size(X, 1)
            cost = cost + dtwc.distance.dtw(X(s, :), X(c.MedoidIndices(c.Labels(s)), :), ...
                                            settings{:});
        end
        verifyEqual(testCase, c.Inertia, cost, 'RelTol', 1e-12, sprintf('case %d', i));
    end
end

function test_dtwclustering_predict_and_score_read_the_fitted_medoids(testCase)
%   predict is the nearest medoid under the fitted distance and score minus the
%   total distance to the nearest medoids, both by dtwc.distance.dtw: on the
%   training series they are C++'s Labels and -Inertia, and nothing is refitted.
    X = [0 1; 3 8; 5 2; 6 4];
    c = dtwc.DTWClustering('NClusters', 2, 'NInit', 2).fit(X);
    verifyEqual(testCase, c.predict(X), c.Labels);
    verifyEqual(testCase, c.score(X), -c.Inertia, 'AbsTol', 1e-12);
    verifyEqual(testCase, c.predict({[6 4 4], 0}), [1 1]);
    verifyError(testCase, @() c.predict({magic(3)}), 'dtwc:invalidArgument');   % as fit refuses it
    verifyEqual(testCase, [c.Labels; c.MedoidIndices(c.Labels)], [1 2 1 1; 3 2 3 3]);
end

function test_keys_are_python_words_in_camel_case(testCase)
%   The same words in every language, each in its own case.
%   dtwc.cluster's keys are Python's cluster() keywords (the binding's Config
%   less n_clusters, which k names) and DTWClustering's settable properties are
%   Python's DTWClustering parameters, in CamelCase.
    cluster_words = {'name', 'ram_limit', 'method', 'band', 'metric', 'variant', 'max_iter', 'n_init', ...
        'dc', 'wdtw_g', 'adtw_penalty', 'sdtw_gamma', 'msm_c', 'twe_nu', 'twe_lambda', ...
        'mv_mode', 'missing_strategy', 'sample_size', 'n_samples', 'seed', 'batch_size', ...
        'linkage', 'solver', 'mip_gap', 'time_limit', 'no_warm_start', 'numeric_focus', ...
        'mip_focus', 'verbose_solver', 'lr_max_nodes', 'device', 'gpu_precision', 'gpu_share', 'fallback', ...
        'matrix_dtype', 'verbose', 'no_report'};
    estimator_words = {'n_clusters', 'method', 'variant', 'band', 'max_iter', 'n_init', ...
        'wdtw_g', 'adtw_penalty', 'sdtw_gamma', 'msm_c', 'twe_nu', 'twe_lambda', 'mv_mode', ...
        'missing_strategy', 'metric', 'batch_size', 'random_state', 'device', 'fallback'};
    camel = @(words) sort(cellfun(@(w) strjoin(cellfun(@(p) [upper(p(1)) p(2:end)], ...
        strsplit(w, '_'), 'UniformOutput', false), ''), words, 'UniformOutput', false));

    err = capture_error(@() dtwc.cluster(testCase.TestData.X, 2, 'NoSuchKey', 1));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    listed = regexp(err.message, '^unknown key ''NoSuchKey''\. Valid: (.*)\.$', 'tokens', 'once');
    verifyEqual(testCase, sort(strsplit(listed{1}, ', ')), camel(cluster_words));

    verifyEqual(testCase, dtwc.DTWClustering().Method, 'auto');   % Python's default

    mc = ?dtwc.DTWClustering;
    settable = {mc.PropertyList(strcmp({mc.PropertyList.SetAccess}, 'public')).Name};
    verifyEqual(testCase, sort(settable), camel(estimator_words));
end

function test_fast_pam_mex_rejects_invalid_seed_before_cast(testCase)
%   Direct gateway calls are defensive even when bypassing inputParser.
    prob = dtwc.Problem('invalid_seed');
    prob.set_data((0:3)' + [0 0.01 -0.02 0.03]);
    call = @(seed) dtwc_mex('fast_pam', prob.get_handle(), 2, 100, seed);
    verifyError(testCase, @() call(-1), 'dtwc:invalidArgument');
    verifyError(testCase, @() call(NaN), 'dtwc:invalidArgument');
    verifyError(testCase, @() call(flintmax + 1), 'dtwc:invalidArgument');
end

function test_tier1_cluster_unknown_method_raises(testCase)
%   Unknown method -> dtwc:invalidArgument (never silently PAM).
    verifyError(testCase, ...
        @() dtwc.cluster(testCase.TestData.X, 2, 'Method', 'no_such_method'), ...
        'dtwc:invalidArgument');
end

function test_tier1_result_score_names(testCase)
%   Result.score(name) for every accepted score name.
    res = dtwc.cluster(testCase.TestData.X, testCase.TestData.k);
    for nm = {'silhouette', 'davies_bouldin', 'dunn', 'calinski_harabasz', 'inertia'}
        s = res.score(nm{1});
        verifyTrue(testCase, isscalar(s) && isnumeric(s), ...
            sprintf('score(%s) must return a numeric scalar', nm{1}));
    end
    verifyError(testCase, @() res.score('nope'), 'dtwc:invalidArgument');
end

function test_tier1_result_save_and_plot(testCase)
%   Result.save(dir) writes the 4 CSVs and the run report; Result.plot() renders (headless).
    res = dtwc.cluster(testCase.TestData.X, testCase.TestData.k);
    outdir = fullfile(tempdir, ['dtwc_parity_' num2str(feature('getpid'))]);
    testCase.addTeardown(@() rmdir(outdir, 's'));
    res.save(outdir);
    nm = 'dataset';
    for suffix = {'_labels.csv', '_medoids.csv', '_distance_matrix.csv', '_silhouettes.csv', '_report.txt'}
        f = fullfile(outdir, [nm suffix{1}]);
        verifyTrue(testCase, isfile(f), sprintf('save() must emit %s', suffix{1}));
    end
    ax = res.plot();
    verifyTrue(testCase, isa(ax, 'matlab.graphics.axis.Axes'));
    close(ax.Parent);
    % Three series: a 1 x 3 CData would read as one RGB colour.
    ax = dtwc.cluster(testCase.TestData.X(1:3, :), 2).plot('Visible', 'off');
    verifySize(testCase, ax.Children(end).CData, [3 1]);
    close(ax.Parent);
end

function test_a_saved_result_does_not_own_the_run(testCase)
%   save/load must not carry the C++ handle: clearing the loaded copy frees nothing.
    res = dtwc.cluster(testCase.TestData.X, testCase.TestData.k);
    mat_path = [tempname '.mat'];
    testCase.addTeardown(@() delete(mat_path));
    save(mat_path, 'res');
    loaded = load(mat_path);
    clear loaded;
    verifyTrue(testCase, isscalar(res.score('silhouette')));
end

function test_device_names_are_read_by_the_cpp_grammar(testCase)
%   MATLAB has no device grammar of its own. dtwc.device and
%   Problem.set_device read a name with C++ dtwc::detail::parse_device (it
%   trims and ignores case) and report it as C++ dtwc::device() does, so a
%   malformed ordinal is C++'s DeviceError, verbatim, on every build.
    previous = dtwc.device();
    restore = onCleanup(@() dtwc.device(previous)); %#ok<NASGU>
    verifyEqual(testCase, dtwc.device(' CPU '), 'cpu');
    unknown = ['[dtwc] unknown device ''gpu:x''. Valid devices: cpu, gpu, ' ...
               'gpu:N, cpu+gpu, cpu+gpu:N (aliases cuda, cuda:N).'];
    prob = dtwc.Problem('grammar');
    for request = {@() dtwc.device('gpu:x'), @() prob.set_device('gpu:x')}
        verifyError(testCase, request{1}, 'dtwc:deviceError');
        try
            request{1}();
        catch err
            verifyEqual(testCase, err.message, unknown);
        end
    end
end

function test_cpu_gpu_is_a_device_word_refused_as_cpp_refuses_it(testCase)
%   'cpu+gpu' is read by C++'s grammar wherever a device name goes: dtwc.device,
%   Problem.set_device, Problem's Device key and cluster's. Where this build has
%   no CUDA each raises C++'s DeviceError (the hybrid refusal) with the reason
%   dtwc.test.gpu() reports; a CUDA build selects it, and refuses a missing
%   device at first use, as it does 'gpu'.
    previous = dtwc.device();
    restore = onCleanup(@() dtwc.device(previous)); %#ok<NASGU>
    report = dtwc.test.gpu();
    verifyEqual(testCase, report.hybrid, isempty(report.hybrid_reason));
    if strcmp(report.backend, 'cuda'), return, end
    hybrid = ['device ''cpu+gpu'' splits FastCLARA''s assignment pass and the distance matrix''s fill ' ...
              'between the CPU and a CUDA GPU, but ' report.hybrid_reason '. Use device cpu'];
    prob = dtwc.Problem('hybrid');
    calls = {@() dtwc.device('cpu+gpu'), @() prob.set_device('cpu+gpu:1'), ...
             @() dtwc.Problem('hybrid_device', 'Device', 'cpu+gpu'), ...
             @() dtwc.cluster(testCase.TestData.X, 2, 'Device', 'cpu+gpu', 'Method', 'pam')};
    for i = 1:numel(calls)
        err = capture_error(calls{i});
        verifyEqual(testCase, err.identifier, 'dtwc:deviceError', sprintf('call %d', i));
        verifyNotEmpty(testCase, strfind(err.message, hybrid), sprintf('call %d: %s', i, err.message));
    end
    verifyEqual(testCase, dtwc.device(), previous);
end

function test_gpu_share_is_one_key_with_cpps_range_and_device_refusals(testCase)
%   GpuShare (cluster's key, Problem.set_gpu_share) reaches C++: a value outside
%   -1 and [0, 1] and a forced one on a device other than cpu+gpu are
%   dtwc:invalidArgument in C++'s words, the same as dtwc_cl's --gpu-share and
%   Python's gpu_share. On a build that runs cpu+gpu a forced share is the
%   split's, which the run report says.
    outOfRange = 'the share must be -1 (measured) or in [0, 1]; got 1.500000.';
    prob = dtwc.Problem('share');
    err = capture_error(@() prob.set_gpu_share(1.5));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ['Problem::set_gpu_share: ' outOfRange]);
    err = capture_error(@() dtwc.cluster(testCase.TestData.X, 2, 'GpuShare', 1.5));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyNotEmpty(testCase, strfind(err.message, outOfRange));

    refused = ['run: gpu_share splits the distance matrix''s fill and FastCLARA''s pass of device cpu+gpu, ' ...
               'but the device is cpu, which would ignore it; leave gpu_share at -1.'];
    err = capture_error(@() dtwc.cluster(testCase.TestData.X, 2, 'Device', 'cpu', 'Method', 'onebatch', ...
                                         'GpuShare', 0.5));
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, refused);
    prob.set_data(testCase.TestData.X);
    prob.set_n_clusters(2);
    prob.set_gpu_share(0.5);
    err = capture_error(@() prob.fill_distance_matrix());
    verifyEqual(testCase, err.identifier, 'dtwc:invalidArgument');
    verifyEqual(testCase, err.message, ['Problem::fill_distance_matrix: gpu_share splits the fill of device ' ...
                                        'cpu+gpu, but the device is cpu, which would ignore it; leave gpu_share at -1.']);
    prob.set_gpu_share(-1);
    prob.fill_distance_matrix();
    verifyTrue(testCase, prob.is_distance_matrix_filled());

    report = dtwc.test.gpu();
    if report.hybrid
        res = dtwc.cluster(testCase.TestData.X, 2, 'Device', 'cpu+gpu', 'Method', 'pam', ...
                           'GpuPrecision', 'fp64', 'GpuShare', 0.5);
        verifyNotEmpty(testCase, strfind(regexprep(res.report, '\s+', ' '), 'share 0.5, forced')); % the report wraps its notes
    end
end

function test_fallback_runs_a_gpu_request_the_kernels_cannot_run_on_the_cpu(testCase)
%   A GPU Device with a Variant no GPU kernel runs (and, on a build with no GPU backend, any GPU Device) is C++'s
%   dtwc:deviceError; with 'Fallback' true the same call computes on the CPU, says so on stderr and in the run report,
%   and the Result reports the device that ran. cdist, Problem and DTWClustering take the same word.
    X = testCase.TestData.X;
    request = {'Device', 'gpu', 'Variant', 'wdtw'};
    verifyError(testCase, @() dtwc.cluster(X, 2, request{:}), 'dtwc:deviceError');
    res = dtwc.cluster(X, 2, request{:}, 'Fallback', true);
    cpu = dtwc.cluster(X, 2, 'Device', 'cpu', 'Variant', 'wdtw');
    verifyEqual(testCase, res.device, 'cpu');
    verifyEqual(testCase, res.labels, cpu.labels);
    verifyEqual(testCase, res.cost, cpu.cost);
    verifySubstring(testCase, regexprep(res.report, '\s+', ' '), 'device cpu (gpu requested; fallback: ');

    verifyError(testCase, @() dtwc.distance.cdist(X, X, request{:}), 'dtwc:deviceError');
    verifyEqual(testCase, dtwc.distance.cdist(X, X, request{:}, 'Fallback', true), ...
                dtwc.distance.cdist(X, X, 'Device', 'cpu', 'Variant', 'wdtw'));
    prob = dtwc.Problem('fallback', 'Device', 'gpu', 'Fallback', true);   % kept on every build: a fill decides
    prob.set_data(X);
    prob.set_variant('wdtw');
    prob.fill_distance_matrix();
    verifyTrue(testCase, prob.is_distance_matrix_filled());
    estimator = dtwc.DTWClustering('NClusters', 2, 'Variant', 'wdtw', 'Device', 'gpu', 'Fallback', true);
    reference = dtwc.DTWClustering('NClusters', 2, 'Variant', 'wdtw', 'Device', 'cpu');
    verifyEqual(testCase, estimator.fit(X).Labels, reference.fit(X).Labels);
end

function test_hpc_is_a_device_error_as_in_cpp(testCase)
%   hpc is Python's: it submits a whole run to SLURM. C++ refuses it with a
%   DeviceError naming Python and slurm_remote.sh; MATLAB reads the same grammar,
%   so every route that takes a device name refuses it alike and the process
%   device is left alone.
    previous = dtwc.device();
    restore = onCleanup(@() dtwc.device(previous)); %#ok<NASGU>
    X = testCase.TestData.X;
    routes = {@() dtwc.device('hpc'), ...
              @() dtwc.Problem('hpc', 'Device', 'hpc'), ...
              @() dtwc.Problem('hpc').set_device('hpc'), ...
              @() dtwc.DTWClustering('NClusters', 2, 'Device', 'hpc').fit(X)};
    for route = routes
        verifyError(testCase, route{1}, 'dtwc:deviceError');
        try
            route{1}();
        catch err
            verifySubstring(testCase, err.message, 'slurm_remote.sh');
        end
    end
    verifyEqual(testCase, dtwc.device(), previous);
end

function test_tier1_cdist_surface(testCase)
%   Cross-collection cdist exists and runs on CPU.
    D = dtwc.cdist(testCase.TestData.X(1:2, :), testCase.TestData.X(3:5, :));
    verifySize(testCase, D, [2 3]);
    D2 = dtwc.distance.cdist(testCase.TestData.X(1:2, :), testCase.TestData.X(3:5, :));
    verifyEqual(testCase, D, D2, 'AbsTol', 1e-12);
end

% =========================================================================
%  Tier 2 — Problem config setters
% =========================================================================

function test_problem_setters_all_callable(testCase)
%   Every MATLAB-column setter on dtwc.Problem.
    prob = dtwc.Problem('setters');
    prob.set_data(testCase.TestData.X);
    prob.set_n_clusters(2);
    prob.set_method('kmedoids');
    prob.set_band(3);
    prob.set_max_iter(50);
    prob.set_n_repetitions(1);
    prob.set_variant('wdtw', 0.1);
    prob.set_variant('standard');
    prob.set_missing_strategy('error');
    prob.set_distance('Variant', 'ddtw', 'Metric', 'squared_euclidean');
    prob.set_distance('Variant', 'standard', 'MvMode', 'independent');
    ok = prob.set_solver('highs');
    verifyTrue(testCase, islogical(ok));
    prob.set_verbose(false);
    prob.set_gpu_precision('auto');
    prob.set_ram_limit('1.5G'); % read as dtwc_cl reads --ram-limit
    verifyEqual(testCase, prob.RamLimit, 1610612736);
    prob.set_ram_limit(0);
    verifyEqual(testCase, prob.size(), 6);
end

function test_problem_set_mip_settings_roundtrip(testCase)
%   set_mip_settings(struct) + get_mip_settings (MIPSettings).
    prob = dtwc.Problem('mip');
    s = struct('mip_gap', 1e-4, 'time_limit_sec', 30, 'warm_start', false);
    prob.set_mip_settings(s);
    got = prob.get_mip_settings();
    verifyEqual(testCase, got.mip_gap, 1e-4, 'AbsTol', 1e-12);
    verifyEqual(testCase, got.time_limit_sec, 30);
    verifyEqual(testCase, got.warm_start, false);
    err = capture_error(@() prob.set_mip_settings(struct('lr_root', 'subgradient')));   % a leftover or a typo is refused
    verifyEqual(testCase, {err.identifier, err.message}, {'dtwc:invalidArgument', ...
        ['unknown mip setting ''lr_root''. Valid: mip_gap, time_limit_sec, warm_start, numeric_focus, ' ...
         'mip_focus, verbose_solver, lr_max_nodes.']});
end

function test_problem_set_mip_settings_lr_max_nodes(testCase)
%   lr_max_nodes round-trips and rejects a non-integer, as other int fields do.
    prob = dtwc.Problem('lr_nodes');
    verifyEqual(testCase, prob.get_mip_settings().lr_max_nodes, 2000000);
    prob.set_mip_settings(struct('lr_max_nodes', 12345));
    verifyEqual(testCase, prob.get_mip_settings().lr_max_nodes, 12345);
    verifyError(testCase, @() prob.set_mip_settings(struct('lr_max_nodes', 1.5)), ...
                ?MException);
    verifyEqual(testCase, prob.get_mip_settings().lr_max_nodes, 12345);
end

function test_problem_set_data_ragged(testCase)
%   Ragged input via a cell array of numeric vectors.
    prob = dtwc.Problem('ragged');
    C = {[1 2 3 4], [1 2 3 4 5 6], [9 9 9]};
    prob.set_data(C);
    verifyEqual(testCase, prob.size(), 3);
end

function test_problem_set_data_names(testCase)
%   Series names alongside the data matrix.
    prob = dtwc.Problem('named');
    names = {'a', 'b', 'c', 'd', 'e', 'f'};
    prob.set_data(testCase.TestData.X, names);
    verifyEqual(testCase, prob.size(), 6);
end

function test_problem_set_data_ndim_multivariate(testCase)
%   ndim multivariate (interleaved layout); L must be divisible by ndim.
    prob = dtwc.Problem('mv');
    prob.set_data(testCase.TestData.X, {}, 2);   % 8 cols -> 4 timesteps x 2 features
    verifyEqual(testCase, prob.size(), 6);
    prob.fill_distance_matrix();
    verifyTrue(testCase, prob.is_distance_matrix_filled());

    prob.set_distance('MvMode', 'independent');
    verifyFalse(testCase, prob.is_distance_matrix_filled());
    D_ind = prob.distance_matrix();
    verifyEqual(testCase, D_ind, dtwc.distance.cdist(testCase.TestData.X, 'Ndim', 2, 'MvMode', 'independent'), ...
                'RelTol', 1e-12);
end

% =========================================================================
%  Tier 2 — Problem distance-matrix & clustering methods
% =========================================================================

function test_problem_methods_all_callable(testCase)
%   refresh/read/max_distance/dist_by_ind/fill/distance_matrix/set/cluster.
    prob = dtwc.Problem('methods');
    prob.set_data(testCase.TestData.X);
    prob.fill_distance_matrix();
    verifyTrue(testCase, prob.is_distance_matrix_filled());

    D = prob.distance_matrix();
    verifySize(testCase, D, [6 6]);
    verifyEqual(testCase, prob.dist_by_ind(1, 2), D(1, 2), 'AbsTol', 1e-10);
    verifyGreaterThanOrEqual(testCase, prob.max_distance(), 0);

    % In-place clustering on the filled matrix.
    prob.set_n_clusters(2);
    prob.cluster();
    verifyGreaterThanOrEqual(testCase, prob.find_total_cost(), 0);

    % Remaining methods exercised as isolated callable live paths.
    prob.set_distance_matrix(D);
    prob.refresh_distance_matrix();             % clears cached matrix
    csvpath = fullfile(tempdir, 'dtwc_parity_D.csv');
    testCase.addTeardown(@() delete(csvpath));
    writematrix(D, csvpath);
    prob.read_distance_matrix(csvpath);
    verifyEqual(testCase, prob.distance_matrix(), D, 'RelTol', 1e-10);
end

function test_problem_writeback_replaces_poisoned_state(testCase)
%   The Problem's stored labels and medoids are overwritten by each clustering
%   call: after a k = 3 fast_pam, a k = 2 call leaves the k = 2 result stored.
%   All 28 off-diagonal L1-DTW distances of X are distinct; the k = 2 optimum
%   is the unique medoid set {2, 7}, cost 87 (the next best is 89).
    X = [ 0  1  0  2;  1  0  2  1;  3  5  2  4;  6  2  7  3; ...
         20 21 19 22; 22 18 25 20; 26 25 29 23; 31 28 27 35];
    prob = dtwc.Problem('writeback');
    prob.set_data(X);
    poison = dtwc.fast_pam(prob, 3, 'MaxIter', 100, 'Seed', 29);
    verifyEqual(testCase, poison.labels, [2 2 2 2 1 1 1 3]);
    verifyEqual(testCase, poison.medoid_indices, [6 2 8]);
    verifyEqual(testCase, prob.labels(), poison.labels);
    verifyEqual(testCase, prob.medoids(), poison.medoid_indices);
    target = dtwc.fast_pam(prob, 2, 'MaxIter', 100, 'Seed', 42);
    verifyEqual(testCase, target.labels, [2 2 2 2 1 1 1 1]);
    verifyEqual(testCase, target.medoid_indices, [7 2]);
    verifyEqual(testCase, target.total_cost, 87);
    verifyEqual(testCase, prob.labels(), target.labels);
    verifyEqual(testCase, prob.medoids(), target.medoid_indices);
    verifyEqual(testCase, prob.n_clusters(), 2);
end

function test_problem_semantic_setters_invalidate_dense_cache(testCase)
%   Semantic setters must discard distances computed under the prior contract.
    prob = dtwc.Problem('semantic_mutation');
    prob.set_missing_strategy('zero_cost');
    prob.set_data([0 NaN 2; 0 2 2]);
    verifyEqual(testCase, prob.dist_by_ind(1, 2), 0, 'AbsTol', 0);

    prob.set_missing_strategy('interpolate');
    verifyFalse(testCase, prob.is_distance_matrix_filled());
    verifyEqual(testCase, prob.dist_by_ind(1, 2), 1, 'AbsTol', 1e-12);

    D = [0 123; 123 0];
    prob.set_distance_matrix(D);
    prob.set_gpu_precision('fp64');
    verifyFalse(testCase, prob.is_distance_matrix_filled());
end

function test_problem_read_accessors(testCase)
%   Read accessors: size / n_clusters / name / labels / medoids.
    prob = make_filled_problem(testCase);
    verifyEqual(testCase, prob.size(), 6);
    verifyEqual(testCase, prob.n_clusters(), 2);
    verifyEqual(testCase, prob.name(), 'parity');
    verifyNumElements(testCase, prob.labels(), 6);
    verifyNumElements(testCase, prob.medoids(), 2);
end

function test_customer_qa_matlab_fixes(testCase)
%   Regression checks for Step 3 fixes: Problem('Device',...), string names,
%   set_variant msm/twe + extra-arg rejection, 'single' alias, CamelCase
%   set_mip_settings/set_checkpoint, Result.plot Visible, and cdist odd-arg guard.
    X = testCase.TestData.X;
    prob = dtwc.Problem('Device', 'cpu');
    verifyEqual(testCase, prob.name(), '');
    prob.set_data(X, string({'a', 'b', 'c', 'd', 'e', 'f'}));

    prob.set_variant('msm', 5.0);
    d_msm = prob.dist_by_ind(1, 4);
    verifyEqual(testCase, d_msm, dtwc.distance.dtw(X(1, :), X(4, :), 'Variant', 'msm', 'MsmC', 5.0), 'AbsTol', 1e-12);

    prob.set_variant('twe', 0.02, 2.5);
    d_twe = prob.dist_by_ind(1, 4);
    verifyEqual(testCase, d_twe, dtwc.distance.dtw(X(1, :), X(4, :), 'Variant', 'twe', 'TweNu', 0.02, 'TweLambda', 2.5), 'AbsTol', 1e-12);

    verifyError(testCase, @() prob.set_variant('standard', 1.0), 'dtwc:invalidArgument');
    verifyError(testCase, @() prob.set_variant('twe', 0.01, 1.0, 2.0), 'dtwc:invalidArgument');

    prob.set_mip_settings(struct('MipGap', 1e-3, 'TimeLimit', 15, 'WarmStart', false));
    mip = prob.get_mip_settings();
    verifyEqual(testCase, mip.mip_gap, 1e-3, 'AbsTol', 1e-12);
    verifyEqual(testCase, mip.time_limit_sec, 15);
    verifyEqual(testCase, mip.warm_start, false);

    prob.set_checkpoint(struct('Directory', './tmp_ckpt', 'RowInterval', 50, 'Enabled', false));
    ckpt = prob.get_checkpoint();
    verifyEqual(testCase, ckpt.directory, './tmp_ckpt');
    verifyEqual(testCase, ckpt.save_interval, 50);
    verifyEqual(testCase, ckpt.enabled, false);

    res = dtwc.cluster(X, 2, 'MatrixDtype', 'single');
    verifyClass(testCase, res.distance_matrix(), 'single');
    ax = res.plot('Visible', 'off');
    verifyEqual(testCase, char(get(ancestor(ax, 'figure'), 'Visible')), 'off');
    close(ancestor(ax, 'figure'));

    verifyError(testCase, @() dtwc.distance.cdist(X, 'Band', 3, 'Metric'), 'dtwc:invalidArgument');
end

% =========================================================================
%  Helpers
% =========================================================================

function D = routed_matrix(X, metric)
%ROUTED_MATRIX The matrix DTWClustering's Problem fills under `metric`.
    prob = dtwc.Problem('routed');
    prob.set_data(X);
    prob.set_distance('Metric', metric);
    prob.fill_distance_matrix();
    D = prob.distance_matrix();
end

function err = capture_error(fn)
%CAPTURE_ERROR Run fn and return the MException it must raise.
    err = [];
    try
        fn();
    catch caught
        err = caught;
    end
    assert(~isempty(err), 'expected an error, none was raised');
end
