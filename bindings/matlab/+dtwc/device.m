function out = device(name)
%DEVICE Get or set the process-wide compute device.
%
%   name = dtwc.device()          % get the current normalised device name
%   name = dtwc.device('cpu')     % set the device; returns the normalised name
%
%   Accepts: 'cpu', 'gpu', 'gpu:N', 'cuda', 'cuda:N', 'cpu+gpu' (FastCLARA's
%   assignment pass and the distance matrix's fill split between the CPU and a
%   CUDA GPU) and 'cpu+gpu:N' (case-insensitive).
%   Delegates to C++ dtwc::device(), the process-wide default of the C++ core.
%
%   No silent fallback: an unknown name, 'gpu' on a build without a GPU backend,
%   'cpu+gpu' on a build without CUDA, or 'hpc' (Python's dtwcpp.device("hpc")
%   submits a run to SLURM; MATLAB computes where it starts) raises a
%   'dtwc:deviceError' -- the device is never quietly downgraded to CPU. A call
%   can ask for it, loudly: dtwc.cluster, dtwc.distance.cdist, dtwc.Problem and
%   dtwc.DTWClustering take 'Fallback', true (this default has none).
%
%   See also dtwc.cluster, dtwc.DTWClustering

%> @file device.m
%> @brief Global compute-device get/set.
%> @author Volkan Kumtepeli
%> @date 07 Jul 2026
    if nargin < 1
        out = dtwc_mex('get_device');
    else
        out = dtwc_mex('set_device', char(name));
    end
end
