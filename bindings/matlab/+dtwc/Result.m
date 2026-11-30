classdef Result < handle
%RESULT Clustering outcome.
%
%   Returned by dtwc.cluster(). It keeps the run's C++ dtwc::Result, so score(),
%   save() and distance_matrix() are C++'s (scores::score and the writer dtwc_cl
%   uses): the scores and the result files, series names included, are the
%   CLI's, byte for byte. A run that streamed its series (an Arrow IPC file
%   beyond RamLimit) holds none: its score() and distance_matrix(), so plot(),
%   raise dtwc:invalidArgument, and save() writes its labels and medoids, as
%   dtwc_cl does, and the report.
%
%   Properties
%   ----------
%   labels     : double row vector, the 1-based cluster of each series.
%   medoids    : double row vector, the 1-based medoid series of each cluster.
%   cost       : double, the total DTW distance of the series to their medoids.
%   device     : char, the device the run computed on ('cpu', 'gpu', 'gpu:N', 'cpu+gpu' or 'cpu+gpu:N'):
%                'cpu' where a GPU Device fell back to it (Fallback).
%   report     : char, the run report, the text dtwc_cl writes to <name>_report.txt
%                (the run's machine, memory plan, stages and result); '' under
%                NoReport.
%   method     : char, the clustering method that ran (auto resolved: 'pam', 'clara', ...).
%   iterations : double, the method's iteration count.
%   converged  : logical, whether the method converged within MaxIter.
%
%   Methods
%   -------
%   score(name)      : 'silhouette', 'davies_bouldin', 'dunn', 'calinski_harabasz', 'inertia'
%   distance_matrix(): full N x N matrix (fills on demand for matrix-free methods)
%   save(dir)        : write CSVs and <name>_report.txt into DIR
%   plot(...)        : 2-D classical MDS plot; optional 'Visible', 'on'|'off'
%
%   See also dtwc.cluster, dtwc.silhouette

%> @file Result.m
%> @brief Clustering outcome returned by dtwc.cluster.
%> @author Volkan Kumtepeli
%> @date 07 Jul 2026
    properties (SetAccess = private)
        labels
        medoids
        cost
        device
        report
        method
        iterations
        converged
    end

    properties (Access = private, Transient)
        Handle uint64 = uint64(0)   % the run's C++ dtwc::Result, in the MEX; a saved copy holds none
    end

    properties (Access = private)
        Name                        % the run's name, plot's title
    end

    methods
        function obj = Result(out)
        %RESULT Made by dtwc.cluster from what dtwc_mex('run_workflow', ...) returns.
            obj.Handle = out.handle;
            obj.labels = out.labels;
            obj.medoids = out.medoids;
            obj.cost = out.cost;
            obj.device = out.device;
            obj.Name = out.name;
            obj.report = out.report;
            obj.method = out.method;
            obj.iterations = out.iterations;
            obj.converged = out.converged;
        end

        function delete(obj)
        %DELETE Release the run's C++ Result.
            if obj.Handle > 0
                try
                    dtwc_mex('Result_delete', obj.Handle);
                catch
                    % MEX may be unloaded during MATLAB shutdown
                end
                obj.Handle = uint64(0);
            end
        end

        function s = score(obj, name)
        %SCORE A clustering-quality score by name, computed by C++.
        %   s = res.score('silhouette')        % the MEAN silhouette
        %   s = res.score('davies_bouldin')    % also 'dunn', 'calinski_harabasz', 'inertia'
        %
        %   A matrix-free run (onebatch, clara, tadpole) fills the matrix first.
            s = dtwc_mex('Result_score', obj.Handle, char(name));
        end

        function D = distance_matrix(obj)
        %DISTANCE_MATRIX The N x N DTW distances, filled first after a matrix-free
        %   run, at the width the run stored them: single under MatrixDtype 'float32'.
            D = dtwc_mex('Result_distance_matrix', obj.Handle);
        end

        function save(obj, dir)
        %SAVE Write the result files into DIR, then the run report.
        %   res.save(outdir)
        %
        %   <name>_labels.csv, <name>_medoids.csv, <name>_distance_matrix.csv and
        %   <name>_silhouettes.csv, written by the C++ writer dtwc_cl uses (C++
        %   Result::save), so the series names are the dataset's and the bytes are
        %   the CLI's; then the run report, <name>_report.txt, last (none under
        %   NoReport). A streamed run writes its labels and medoids and the report.
            dtwc_mex('Result_save', obj.Handle, char(dir));
        end

        function varargout = plot(obj, varargin)
        %PLOT Classical-MDS 2D scatter of the distance matrix, coloured by cluster.
        %   res.plot()                      % uses MATLAB DefaultFigureVisible
        %   res.plot('Visible', 'off')      % override figure visibility ('on' or 'off')
        %
        %   Uses a manual classical MDS (Torgerson 1952; Gower 1966 — double-centred
        %   squared-distance eigen-decomposition) so no toolbox dependency is required.
            p = inputParser;
            addParameter(p, 'Visible', get(groot, 'DefaultFigureVisible'), ...
                         @(v) (ischar(v) || (isstring(v) && isscalar(v)) || isa(v, 'matlab.lang.OnOffSwitchState')) ...
                         && any(strcmpi(char(v), {'on', 'off'})));
            parse(p, varargin{:});

            D = obj.distance_matrix();
            n = size(D, 1);
            if n < 2
                coords = zeros(n, 2);
            else
                D2 = D.^2;
                row_mean = mean(D2, 2);
                col_mean = mean(D2, 1);
                B = -0.5 * (D2 - row_mean - col_mean + mean(row_mean));
                B = (B + B') / 2;                 % symmetrise against round-off
                [V, E] = eig(B);
                [ev, idx] = sort(diag(E), 'descend');
                ev = max(ev, 0);
                coords = V(:, idx(1:2)) * diag(sqrt(ev(1:2)));
            end

            f = figure('Visible', char(p.Results.Visible));
            ax = axes('Parent', f);
            scatter(ax, coords(:, 1), coords(:, 2), 36, double(obj.labels(:)), 'filled');
            if ~isempty(obj.medoids)
                hold(ax, 'on');
                scatter(ax, coords(obj.medoids, 1), coords(obj.medoids, 2), ...
                        160, 'k', 'p', 'filled', 'DisplayName', 'medoids');
                legend(ax, 'show', 'Location', 'best');
            end
            title(ax, sprintf('%s: %d clusters (MDS)', obj.Name, numel(obj.medoids)));
            xlabel(ax, 'MDS-1'); ylabel(ax, 'MDS-2');
            if nargout > 0, varargout{1} = ax; end
        end
    end
end
