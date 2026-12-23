function H = fm_entropy(p)
% Shannon functional in nats.
p = p(p > 0); H = -sum(p .* log(p));
end
