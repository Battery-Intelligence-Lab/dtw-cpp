function D = cdist(X, varargin)
%CDIST Cross-collection (n_X x n_Y) DTW distance matrix in C++/SIMD/CUDA.
%
%   D = dtwc.distance.cdist(X, Y)
%   D = dtwc.distance.cdist(X)                          % pairwise X vs X
%   D = dtwc.distance.cdist(X, Y, 'Band', 10, 'Metric', 'squared_euclidean')
%   D = dtwc.distance.cdist(X, Y, 'Device', 'gpu', 'GpuPrecision', 'fp32')
%   D = dtwc.distance.cdist(X, Y, 'Device', 'gpu', 'Fallback', true)
%   D = dtwc.distance.cdist(X, Y, 'Ndim', 2, 'MvMode', 'independent', 'MatrixDtype', 'single')
%
%   Options (CamelCase, passed as Name-Value pairs):
%     Variant, Band, Metric, MissingStrategy, WdtwG, AdtwPenalty, SdtwGamma,
%     MsmC, TweNu, TweLambda, MvMode, Ndim, Dtype ('float64'/'float32'/'single'),
%     MatrixDtype ('float64'/'float32'/'single'), Device, GpuPrecision, GpuShare,
%     Fallback.
%
%   A GPU Device that cannot be honoured (no GPU backend or device, a Variant,
%   MissingStrategy, GpuPrecision or number of features the kernels lack) raises
%   dtwc:deviceError, unless 'Fallback' is true, which computes on the CPU and
%   says so once on stderr.
%
%   X and Y may be an N x L numeric matrix (column vectors are N 1-sample
%   series), a cell of numeric vectors, a dtwc.Dataset, or a file/folder path.
%
%   See also dtwc.distance.dtw, dtwc.cdist, dtwc.cluster

%> @file cdist.m
%> @brief Cross-collection DTW distance matrix.
%> @author Volkan Kumtepeli
%> @date 13 Nov 2026
    knownOpts = {'Variant', 'Band', 'Metric', 'MissingStrategy', 'WdtwG', ...
                 'AdtwPenalty', 'SdtwGamma', 'MsmC', 'TweNu', 'TweLambda', ...
                 'MvMode', 'Ndim', 'Dtype', 'Device', 'GpuPrecision', ...
                 'GpuShare', 'Fallback', 'MatrixDtype'};
    hasY = false;
    if isempty(varargin)
        Y = [];
        opts = {};
    elseif (ischar(varargin{1}) || (isstring(varargin{1}) && isscalar(varargin{1}))) ...
            && ~isfile(varargin{1}) && ~isfolder(varargin{1}) ...
            && (mod(numel(varargin), 2) == 0 || any(strcmpi(char(varargin{1}), knownOpts)))
        Y = [];
        opts = varargin;
    else
        hasY = true;
        Y = varargin{1};
        opts = varargin(2:end);
    end

    [opts{:}] = convertStringsToChars(opts{:});
    if mod(numel(opts), 2) ~= 0
        error('dtwc:invalidArgument', 'cdist settings must come in Name-Value pairs.');
    end

    ndim = [];
    dtype = '';   % not given: a Dataset keeps its own, other series are stored as 'float64'
    keep = true(1, numel(opts));
    for i = 1:2:numel(opts)
        if strcmpi(opts{i}, 'Ndim')
            ndim = opts{i + 1};
            keep(i:i+1) = false;
        elseif strcmpi(opts{i}, 'Dtype')
            dtype = dtwc_mex('dtype', char(opts{i + 1}));
            keep(i:i+1) = false;
        end
    end
    mexOpts = opts(keep);

    [xSeries, xDtype, xNdim] = materialize_for_cdist(X, dtype, ndim);
    isOmittedY = ~hasY || (isa(Y, 'double') && isequal(size(Y), [0, 0]));
    if isOmittedY
        ySeries = xSeries;
        yDtype = xDtype;
        yNdim = xNdim;
    else
        [ySeries, yDtype, yNdim] = materialize_for_cdist(Y, dtype, ndim);
    end
    if xNdim ~= yNdim
        error('dtwc:invalidArgument', 'cdist: X.Ndim (%d) and Y.Ndim (%d) must match.', xNdim, yNdim);
    end

    D = dtwc_mex('cdist', dtwc.internal.cast_series(xSeries, xDtype), dtwc.internal.cast_series(ySeries, yDtype), ...
                 double(xNdim), xDtype, yDtype, mexOpts{:});
end

function [series, dtype, effNdim] = materialize_for_cdist(src, givenDtype, requestedNdim)
    if ~isempty(requestedNdim) && ~(isnumeric(requestedNdim) && isscalar(requestedNdim) && isreal(requestedNdim) ...
            && isfinite(requestedNdim) && requestedNdim >= 1 && requestedNdim == fix(requestedNdim))
        error('dtwc:invalidArgument', 'cdist: Ndim must be a positive integer.');
    end
    dtype = givenDtype;
    if isempty(dtype)
        dtype = 'float64';
    end
    if isa(src, 'dtwc.Dataset')
        if ~any(strcmp(givenDtype, {'', src.Dtype}))   % a Dataset keeps its own: refuse another
            error('dtwc:invalidArgument', ['cdist: the Dataset was made with Dtype %s and Dtype %s was given; ' ...
                  'a Dataset keeps the options it was made with, so pass Dtype to dtwc.load, or leave it out.'], ...
                  mat2str(src.Dtype), mat2str(givenDtype));
        end
        [series, ~, dsNdim] = src.as_series();
        dtype = src.Dtype;
        effNdim = dsNdim;
        if ~isempty(requestedNdim) && dsNdim ~= requestedNdim
            error('dtwc:invalidArgument', 'cdist: Dataset Ndim (%d) disagrees with Ndim (%d).', ...
                  dsNdim, requestedNdim);
        end
    elseif ischar(src) || (isstring(src) && isscalar(src))
        ds = dtwc.Dataset(char(src), 0, 0, '', '', dtype, requestedNdim);
        [series, ~, effNdim] = ds.as_series();
        dtype = ds.Dtype;
        if ~isempty(requestedNdim) && effNdim ~= requestedNdim
            error('dtwc:invalidArgument', 'cdist: Dataset Ndim (%d) disagrees with Ndim (%d).', ...
                  effNdim, requestedNdim);
        end
    else
        series = src;
        if isempty(requestedNdim)
            effNdim = 1;
        else
            effNdim = requestedNdim;
        end
    end
end

