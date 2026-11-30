function opts = CheckpointOptions(varargin)
%CHECKPOINTOPTIONS Build a checkpoint-options struct.
%
%   opts = dtwc.CheckpointOptions()
%   opts = dtwc.CheckpointOptions('Directory','./checkpoints', ...
%                                 'SaveInterval',100, 'Enabled',true)
%
%   Name-value keys are Directory, SaveInterval and Enabled. The struct it
%   returns mirrors dtwc::CheckpointOptions {directory, save_interval, enabled};
%   Problem.set_checkpoint also accepts CamelCase struct fields
%   (Directory, SaveInterval / RowInterval, Enabled).
%
%   See also dtwc.save_checkpoint, dtwc.load_checkpoint

%> @file CheckpointOptions.m
%> @brief Checkpoint options struct.
%> @author Volkan Kumtepeli
%> @date 07 Jul 2026
    p = inputParser;
    addParameter(p, 'Directory', './checkpoints', @(v) ischar(v) || isstring(v));
    addParameter(p, 'SaveInterval', 100, @(v) isnumeric(v) && isscalar(v));
    addParameter(p, 'Enabled', false, @(v) islogical(v) || (isnumeric(v) && isscalar(v)));
    parse(p, varargin{:});

    opts = struct('directory', char(p.Results.Directory), ...
                  'save_interval', double(p.Results.SaveInterval), ...
                  'enabled', logical(p.Results.Enabled));
end
