function s = fm_encode(x, d, u)
% Ordinal motif codes 1..d! (lexicographic order of the rank vector).
% u: dither attached to the samples; it resolves ties and commutes with time reversal.
x = x(:)'; N = numel(x); if nargin < 3, u = rand(1, N); end
M = N - d + 1; s = zeros(1, M);
for i = 0:d-1
    c = zeros(1, M); a = (1:M) + i;
    for j = i+1:d-1
        b = (1:M) + j; c = c + (x(b) < x(a) | (x(b) == x(a) & u(b) < u(a)));
    end
    s = s + c * factorial(d - 1 - i);
end
s = s + 1;
end
