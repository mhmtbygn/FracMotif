function F = fm_memory(s, M, alpha)
% End-point fractional motif memory, 1 x M.
n = numel(s); w = fm_kernel(alpha, n); F = accumarray(s(end:-1:1)', w', [M 1])' / sum(w);
end
