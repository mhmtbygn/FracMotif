% Logistic map at r = 4: motif memory, transitions, entropy and irreversibility.
x = zeros(1, 4096); x(1) = 0.3123; for t = 2:4096, x(t) = 4 * x(t-1) * (1 - x(t-1)); end
s = fm_encode(x, 3); F = fm_memory(s, 6, 0.6); [A, P] = fm_transitions(s, 6, 0.6, 1);
fprintf('H = %.4f nats, I = %.4f nats\n', fm_entropy(F), fm_irreversibility(A, 3));
