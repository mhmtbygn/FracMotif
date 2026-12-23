function [A, P] = fm_transitions(s, M, alpha, tau)
% Joint weights A(i,j) and row-normalised probabilities P(i,j) at lag tau.
n = numel(s) - tau; w = fm_kernel(alpha, n); src = s(n:-1:1)'; dst = s(end:-1:tau+1)';
A = accumarray([src dst], w', [M M]) / sum(w); r = sum(A, 2); P = zeros(M); P(r > 0, :) = A(r > 0, :) ./ r(r > 0);
end
