function w = fm_kernel(alpha, n)
% Fractional kernel w(k), k = 0..n-1, by the stable recurrence.
w = ones(1, n); k = 1:n-1; w(2:n) = cumprod((k - 1 + alpha) ./ k);
end
