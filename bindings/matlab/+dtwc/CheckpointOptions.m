function opts = CheckpointOptions(varargin)
%CHECKPOINTOPTIONS Build a checkpoint-options struct.
%
%   opts = dtwc.CheckpointOptions()
%   opts = dtwc.CheckpointOptions('directory','./checkpoints', ...
%                                 'save_interval',100, 'enabled',true)
%
%   Mirrors dtwc::CheckpointOptions {directory, save_interval, enabled}.
%   Problem.set_checkpoint also accepts CamelCase struct fields
%   (Directory, SaveInterval / RowInterval, Enabled).
%
%   See also dtwc.save_checkpoint, dtwc.load_checkpoint

%> @file CheckpointOptions.m
%> @brief Checkpoint options struct.
%> @author Volkan Kumtepeli
%> @date 07 Jul 2026
    p = inputParser;
    addParameter(p, 'directory', './checkpoints', @(v) ischar(v) || isstring(v));
    addParameter(p, 'save_interval', 100, @(v) isnumeric(v) && isscalar(v));
    addParameter(p, 'enabled', false, @(v) islogical(v) || (isnumeric(v) && isscalar(v)));
    parse(p, varargin{:});

    opts = struct('directory', char(p.Results.directory), ...
                  'save_interval', double(p.Results.save_interval), ...
                  'enabled', logical(p.Results.enabled));
end
