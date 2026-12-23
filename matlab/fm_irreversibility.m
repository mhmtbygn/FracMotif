function I = fm_irreversibility(A, d)
% Jensen-Shannon divergence between the forward transition law and its reversed image, 0 <= I <= log(2).
R = fm_reversal(d); B = A.'; B = B(R, R); I = max(0, fm_entropy((A(:) + B(:)) / 2) - (fm_entropy(A(:)) + fm_entropy(B(:))) / 2);
end
