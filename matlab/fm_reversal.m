function R = fm_reversal(d)
% R(c): code of the time-reversed motif c.
Q = sortrows(perms(1:d)); [~, R] = ismember(fliplr(Q), Q, 'rows'); R = R';
end
