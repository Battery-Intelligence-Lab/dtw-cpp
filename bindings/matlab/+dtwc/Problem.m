classdef Problem < handle
%PROBLEM OOP wrapper for the DTWC++ Problem class.
%
%   Manages a C++ Problem object via a uint64 handle. Uses MEX calls for
%   all data transfer and computation. Follows the CasADi pattern:
%   create handle -> configure -> run algorithms -> inspect results.
%
%   Example:
%       prob = dtwc.Problem('my_problem');
%       prob.set_data(randn(20, 100));
%       prob.set_band(10);
%       result = dtwc.fast_pam(prob, 3);
%       sil = dtwc.silhouette(prob);
%
%   See also dtwc.fast_pam, dtwc.silhouette, dtwc.DTWClustering

%> @file Problem.m
%> @brief OOP wrapper for the DTWC++ Problem class.
%> @author Volkan Kumtepeli
%> @date 03 Apr 2026
    properties (Access = private, Transient)
        Handle uint64 = uint64(0)
    end

    properties (Dependent, SetAccess = private)
        Band          % Sakoe-Chiba band, -1 for full DTW (set_band)
        Verbose       % progress messages (set_verbose)
        MaxIter       % iteration limit of the methods (set_max_iter)
        NRepetitions  % restarts of the iterative methods (set_n_repetitions)
        RamLimit      % bytes the Problem may use, 0 automatic (set_ram_limit)
    end

    methods
        function obj = Problem(varargin)
        %PROBLEM Create a new DTWC++ Problem object.
        %   prob = dtwc.Problem()
        %   prob = dtwc.Problem('my_problem')
        %   prob = dtwc.Problem('Device', 'gpu')
        %   prob = dtwc.Problem('my_problem', 'Device', 'gpu')
        %   prob = dtwc.Problem('my_problem', 'Device', 'gpu', 'Fallback', true)
        %
        %   Device: 'cpu' (default), 'gpu', 'gpu:N', 'cuda', 'cuda:N', 'cpu+gpu' or
        %   'cpu+gpu:N' -- the names dtwc.device() accepts. A Problem does not
        %   follow the process-wide dtwc.device(). 'gpu' without a GPU backend and
        %   'cpu+gpu' without CUDA raise dtwc:deviceError, as does 'hpc' (Python's
        %   dtwcpp.device("hpc") submits a run to SLURM; MATLAB computes where it
        %   starts). Fallback true makes the Device a wish: where a fill or a method
        %   starts and the GPU cannot honour it, that call computes on the CPU and
        %   says so once on stderr, and the Problem keeps its request (see set_device).
            name = '';
            nv = varargin;
            if nargin >= 1 && ~(mod(nargin, 2) == 0 ...
                    && (ischar(varargin{1}) || (isstring(varargin{1}) && isscalar(varargin{1}))) ...
                    && any(strcmpi(char(varargin{1}), {'Device', 'Fallback'})))
                name = varargin{1};
                nv = varargin(2:end);
            end
            [nv{:}] = convertStringsToChars(nv{:});
            p = inputParser;
            addParameter(p, 'Device', 'cpu', @(v) ischar(v) || isstring(v));
            addParameter(p, 'Fallback', false, @(v) islogical(v) && isscalar(v));
            parse(p, nv{:});
            obj.Handle = dtwc_mex('Problem_new', char(name), char(p.Results.Device), p.Results.Fallback);
        end

        function delete(obj)
        %DELETE Release the C++ Problem object.
            if obj.Handle > 0
                try
                    dtwc_mex('Problem_delete', obj.Handle);
                catch
                    % MEX may be unloaded during MATLAB shutdown
                end
                obj.Handle = uint64(0);
            end
        end

        function set_data(obj, data, names, ndim, dtype)
        %SET_DATA Load time series data into the Problem.
        %   prob.set_data(X)                    % X: N x L numeric matrix, one series per row
        %   prob.set_data(C)                    % C: cell of numeric vectors, one series each
        %                                       %   (any lengths)
        %   prob.set_data(X, names)             % names: 1xN cellstr or string array labels
        %   prob.set_data(X, names, ndim)       % ndim: features per timestep (multivariate,
        %                                       %   interleaved [t0f0 t0f1 t1f0 ...] layout)
        %   prob.set_data(X, names, ndim, dtype)  % dtype: 'float64'/'double' (default) or
        %                                       %   'float32'/'single', the stored precision
        %
        %   Pass names = {} to auto-derive names "0".."N-1". Series already in
        %   memory are converted as everywhere in the package (dtwc.cluster,
        %   dtwc.load, DTWClustering, compute_distance_matrix): numbers become
        %   doubles, or singles for dtype 'float32' (single data alone stays
        %   double); anything else (a non-numeric, complex, sparse, empty or N-D
        %   series) is refused by C++ with dtwc:invalidArgument naming it.
            if nargin < 3, names = {}; end
            if isstring(names), names = cellstr(names); end
            if nargin < 4, ndim = 1; end
            if nargin < 5, dtype = 'float64'; end
            dtype = dtwc_mex('dtype', char(dtype));
            dtwc_mex('Problem_set_data', obj.Handle, dtwc.internal.cast_series(data, dtype), names, double(ndim), dtype);
        end

        function fill_distance_matrix(obj)
        %FILL_DISTANCE_MATRIX Compute all pairwise DTW distances.
        %   prob.fill_distance_matrix()
            dtwc_mex('Problem_fill_distance_matrix', obj.Handle);
        end

        function d = dist_by_ind(obj, i, j)
        %DIST_BY_IND Get DTW distance between series i and j (1-based).
        %   d = prob.dist_by_ind(i, j)
        %   The first call on a Problem whose matrix is not filled fills it.
            d = dtwc_mex('Problem_dist_by_ind', obj.Handle, double(i), double(j));
        end

        function set_n_clusters(obj, k)
        %SET_N_CLUSTERS Set the number of clusters.
        %   prob.set_n_clusters(k)
            dtwc_mex('Problem_set_n_clusters', obj.Handle, double(k));
        end

        function set_variant(obj, variant, varargin)
        %SET_VARIANT Set the DTW variant.
        %   prob.set_variant('standard')
        %   prob.set_variant('ddtw')
        %   prob.set_variant('wdtw', 0.1)       % g parameter
        %   prob.set_variant('adtw', 2.0)       % penalty
        %   prob.set_variant('softdtw', 0.5)    % gamma
        %   prob.set_variant('msm', 1.0)        % c cost (optional)
        %   prob.set_variant('twe', 0.001, 1.0) % nu and optional lambda
        %
        %   Names are the C++ table's (the CLI's), ignoring case.
            if nargin > 2
                args = cellfun(@double, varargin, 'UniformOutput', false);
                dtwc_mex('Problem_set_variant', obj.Handle, char(variant), args{:});
            else
                dtwc_mex('Problem_set_variant', obj.Handle, char(variant));
            end
        end

        function set_distance(obj, varargin)
        %SET_DISTANCE Set every distance setting at once, by the name-value pairs
        %   dtwc.distance.dtw takes; a setting not named takes its default. A
        %   change drops the distance matrix and the clustering; an invalid one
        %   raises dtwc:invalidArgument and changes nothing.
            [varargin{:}] = convertStringsToChars(varargin{:});
            dtwc_mex('Problem_set_distance', obj.Handle, varargin{:});
        end

        function set_missing_strategy(obj, strategy)
        %SET_MISSING_STRATEGY Set NaN handling strategy.
        %   prob.set_missing_strategy('error')
        %   prob.set_missing_strategy('zero_cost')
        %   prob.set_missing_strategy('arow')
        %   prob.set_missing_strategy('interpolate')
            dtwc_mex('Problem_set_missing_strategy', obj.Handle, char(strategy));
        end

        function set_device(obj, device, varargin)
        %SET_DEVICE Compute on a device: 'cpu', 'gpu', 'gpu:N', 'cuda', 'cuda:N', 'cpu+gpu', 'cpu+gpu:N'.
        %   prob.set_device('gpu')
        %   prob.set_device('gpu', 'Fallback', true)
        %   'gpu:N' is GPU N of this build's GPU backend (CUDA, else Metal,
        %   which has GPU 0 only). A request the device cannot honour (a
        %   variant, missing-data strategy, multivariate data or precision its
        %   kernels lack) raises dtwc:deviceError when distances are computed.
        %   With Fallback true the request is a wish: where a fill or a method
        %   starts and the GPU cannot honour it (no GPU backend or usable GPU, a
        %   variant, missing-data strategy, precision or number of features its
        %   kernels lack, a method with no GPU path), that call computes on the
        %   CPU, saying so once on stderr, and the Problem keeps its request;
        %   set_device then raises nothing a build without a GPU backend would. A
        %   failure once the GPU has begun is a dtwc:deviceError either way.
            p = inputParser;
            addParameter(p, 'Fallback', false, @(v) islogical(v) && isscalar(v));
            parse(p, varargin{:});
            dtwc_mex('Problem_set_device', obj.Handle, char(device), p.Results.Fallback);
        end

        function set_matrix_dtype(obj, dtype)
        %SET_MATRIX_DTYPE The distance matrix's value type: 'float64' (the default) or 'float32'.
        %   prob.set_matrix_dtype('float32')
        %   'float32' stores each distance rounded to a single, half the memory;
        %   costs and scores move by about 6e-8 of themselves, and medoids and
        %   labels can change. distance_matrix() then returns single. A change
        %   drops the distance matrix.
            dtwc_mex('Problem_set_matrix_dtype', obj.Handle, char(dtype));
        end

        function set_gpu_precision(obj, precision)
        %SET_GPU_PRECISION What a GPU computes in: 'auto' (the default), 'fp32', 'fp64'.
        %   prob.set_gpu_precision('fp64')
        %   'auto' is FP32 on consumer CUDA GPUs and on Metal. A change drops
        %   the distance matrix.
            dtwc_mex('Problem_set_gpu_precision', obj.Handle, char(precision));
        end

        function set_gpu_share(obj, share)
        %SET_GPU_SHARE The GPU's share of the work device 'cpu+gpu' splits: -1 or [0, 1].
        %   prob.set_gpu_share(0.5)
        %   -1 (the default) measures the share where the work starts; a value
        %   in [0, 1] forces it, so a run repeats. Another value is
        %   dtwc:invalidArgument, and so is a forced one on a device other than
        %   'cpu+gpu' when the Problem fills or clusters.
            dtwc_mex('Problem_set_gpu_share', obj.Handle, double(share));
        end

        function cost = find_total_cost(obj)
        %FIND_TOTAL_COST Compute total cost of current clustering.
        %   cost = prob.find_total_cost()
            cost = dtwc_mex('Problem_find_total_cost', obj.Handle);
        end

        function set_distance_matrix(obj, D)
        %SET_DISTANCE_MATRIX Set a precomputed distance matrix.
        %   prob.set_distance_matrix(D) where D is NxN symmetric double or single,
        %   stored at the matrix's value type (set_matrix_dtype).
            if ~isa(D, 'single'), D = double(D); end
            dtwc_mex('Problem_set_distance_matrix', obj.Handle, D);
        end

        function filled = is_distance_matrix_filled(obj)
        %IS_DISTANCE_MATRIX_FILLED Check if distance matrix is computed.
        %   filled = prob.is_distance_matrix_filled()
            filled = dtwc_mex('Problem_is_distance_matrix_filled', obj.Handle);
        end

        % =================================================================
        %  Config setters (snake_case).
        % =================================================================

        function set_band(obj, b)
        %SET_BAND Set the Sakoe-Chiba band (-1 = full DTW).
            dtwc_mex('Problem_set_band', obj.Handle, double(b));
        end

        function set_verbose(obj, tf)
        %SET_VERBOSE Enable/disable progress messages.
            dtwc_mex('Problem_set_verbose', obj.Handle, logical(tf));
        end

        function set_ram_limit(obj, limit)
        %SET_RAM_LIMIT Set the memory the Problem may use: bytes, or a size such as '8G'.
        %   0 (the default) is what the process may use when the matrix is
        %   filled: the available memory, or a cgroup's limit. It sizes the slabs
        %   in which a mapped matrix is filled.
            if isstring(limit), limit = char(limit); end
            dtwc_mex('Problem_set_ram_limit', obj.Handle, limit);
        end

        function set_max_iter(obj, n)
        %SET_MAX_ITER Set the maximum iteration count.
            dtwc_mex('Problem_set_max_iter', obj.Handle, double(n));
        end

        function set_n_repetitions(obj, n)
        %SET_N_REPETITIONS Set the number of random restarts.
            dtwc_mex('Problem_set_n_repetition', obj.Handle, double(n));
        end

        function set_method(obj, m)
        %SET_METHOD Set the Problem's method, any dtwc.cluster method name ('auto', 'pam', 'kmedoids', ...).
            dtwc_mex('Problem_set_method', obj.Handle, char(m));
        end

        function ok = set_solver(obj, s)
        %SET_SOLVER Set the MIP solver ('highs' or 'gurobi').
        %   ok = prob.set_solver('highs')  % ok=false leaves the previous solver unchanged if not compiled in
            ok = dtwc_mex('Problem_set_solver', obj.Handle, char(s));
        end

        function set_mip_settings(obj, s)
        %SET_MIP_SETTINGS Configure MIP solver tuning from a struct.
        %   Recognised fields (snake_case or CamelCase): mip_gap (MipGap),
        %   time_limit_sec (TimeLimitSec/TimeLimit), warm_start (WarmStart),
        %   numeric_focus (NumericFocus), mip_focus (MipFocus), verbose_solver
        %   (VerboseSolver), lr_max_nodes (LrMaxNodes). Unknown fields raise
        %   dtwc:invalidArgument, naming them and the valid ones.
            dtwc_mex('Problem_set_mip_settings', obj.Handle, s);
        end

        function s = get_mip_settings(obj)
        %GET_MIP_SETTINGS Return the current MIP settings as a struct.
            s = dtwc_mex('Problem_get_mip_settings', obj.Handle);
        end

        function set_checkpoint(obj, opts)
        %SET_CHECKPOINT Configure automatic mid-fill checkpointing.
        %   prob.set_checkpoint(dtwc.CheckpointOptions('Directory', d, ...
        %                                              'SaveInterval', 100, ...
        %                                              'Enabled', true))
        %
        %   fill_distance_matrix() then saves after every save_interval rows of
        %   the matrix (rounded up to the lane width): the first save writes the
        %   whole matrix, each later one the rows filled since, in place. Fields
        %   are optional; any omitted field keeps its current value. enabled
        %   requires a non-empty directory and save_interval >= 1, both checked
        %   before any distance is computed.
            dtwc_mex('Problem_set_checkpoint', obj.Handle, opts);
        end

        function opts = get_checkpoint(obj)
        %GET_CHECKPOINT Return the current checkpoint options as a struct.
            opts = dtwc_mex('Problem_get_checkpoint', obj.Handle);
        end

        % =================================================================
        %  Distance-matrix & clustering methods.
        % =================================================================

        function refresh_distance_matrix(obj)
        %REFRESH_DISTANCE_MATRIX Clear the cached distance matrix (recompute on next fill).
            dtwc_mex('Problem_refresh_distance_matrix', obj.Handle);
        end

        function read_distance_matrix(obj, path, varargin)
        %READ_DISTANCE_MATRIX Load a distance matrix from a CSV file.
        %   prob.read_distance_matrix(path)
        %   prob.read_distance_matrix(path, 'NotComputed', 'negative')
        %
        %   NotComputed: 'nan' (default), an empty field or NaN marks a pair never
        %   computed; 'negative' also any value below 0, as v1.0.0 wrote -1.
            p = inputParser;
            addParameter(p, 'NotComputed', 'nan', @(v) ischar(v) || isstring(v));
            parse(p, varargin{:});
            dtwc_mex('Problem_read_distance_matrix', obj.Handle, char(path), char(p.Results.NotComputed));
        end

        function d = max_distance(obj)
        %MAX_DISTANCE Largest entry in the distance matrix.
            d = dtwc_mex('Problem_max_distance', obj.Handle);
        end

        function D = distance_matrix(obj)
        %DISTANCE_MATRIX The full NxN distance matrix, filled first if it is not.
            D = dtwc_mex('Problem_get_distance_matrix', obj.Handle);
        end

        function result = cluster(obj)
        %CLUSTER Run the configured clustering method (auto resolved) and return its
        %   result, a struct of labels, medoid_indices, total_cost, iterations and
        %   converged; the labels and medoids are published on the Problem too.
        %   The defaults are 'kmedoids' (Lloyd's k-medoids) and one cluster;
        %   dtwc.cluster takes k and uses 'auto': set_method('auto') for that.
            result = dtwc_mex('Problem_cluster', obj.Handle);
        end

        % =================================================================
        %  Read accessors.
        % =================================================================

        function n = size(obj)
        %SIZE Number of time series in the Problem.
            n = dtwc_mex('Problem_get_size', obj.Handle);
        end

        function k = n_clusters(obj)
        %N_CLUSTERS Number of clusters currently set on the Problem.
            k = dtwc_mex('Problem_n_clusters', obj.Handle);
        end

        function s = name(obj)
        %NAME Problem name.
            s = dtwc_mex('Problem_get_name', obj.Handle);
        end

        function l = labels(obj)
        %LABELS Cluster assignment per series (double, 1-based).
            l = dtwc_mex('Problem_get_clusters', obj.Handle);
        end

        function m = medoids(obj)
        %MEDOIDS Medoid series index per cluster (double, 1-based).
            m = dtwc_mex('Problem_get_centroids', obj.Handle);
        end

        function disp(obj)
        %DISP Display Problem summary.
            try
                info = dtwc_mex('Problem_get_info', obj.Handle);
                fprintf('  dtwc.Problem: "%s"\n', info.name);
                fprintf('    Size: %d series\n', info.size);
                fprintf('    Band: %d\n', info.band);
                fprintf('    Verbose: %d\n', info.verbose);
                fprintf('    Distance matrix filled: %d\n', info.dist_filled);
            catch
                fprintf('  dtwc.Problem [invalid handle]\n');
            end
        end

        function h = get_handle(obj)
        %GET_HANDLE Return the internal C++ handle (for MEX calls).
            h = obj.Handle;
        end

        function v = get.Band(obj)
            v = obj.setting('band');
        end

        function v = get.Verbose(obj)
            v = obj.setting('verbose');
        end

        function v = get.MaxIter(obj)
            v = obj.setting('max_iter');
        end

        function v = get.NRepetitions(obj)
            v = obj.setting('n_repetitions');
        end

        function v = get.RamLimit(obj)
            v = obj.setting('ram_limit');
        end
    end

    methods (Access = private)
        function v = setting(obj, field)
        %SETTING One field of the C++ Problem's settings, as Problem_get_info reports them.
            info = dtwc_mex('Problem_get_info', obj.Handle);
            v = info.(field);
        end
    end
end
