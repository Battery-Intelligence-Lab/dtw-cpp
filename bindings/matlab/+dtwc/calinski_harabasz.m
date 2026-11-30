function ch = calinski_harabasz(prob)
%CALINSKI_HARABASZ Compute the Calinski-Harabasz index (higher is better).
%
%   ch = dtwc.calinski_harabasz(prob)
%
%   Requires prior clustering stored in prob. Inf when the within-cluster
%   scatter is zero and the clusters are distinct; 0 when every cluster
%   coincides.
%
%   See also dtwc.silhouette, dtwc.davies_bouldin, dtwc.dunn

%> @file calinski_harabasz.m
%> @brief Calinski-Harabasz index.
%> @author Volkan Kumtepeli
%> @date 07 Jul 2026
    ch = dtwc_mex('calinski_harabasz', prob.get_handle());
end
