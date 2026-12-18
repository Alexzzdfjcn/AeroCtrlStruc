function tf = ch5_rt_provenance_equal(a,b,tolFields)
%CH5_RT_PROVENANCE_EQUAL Exact provenance match with cross-OS float tolerance on solver fields.
arguments
    a
    b
    tolFields (1,:) string = ["rigid_A","rigid_B","trim","K_A_mach","L_over_D","static_P","eta_delta"]
end
if isequaln(a,b), tf = true;return;end
if ~isstruct(a) || ~isstruct(b) || ~isscalar(a) || ~isscalar(b), tf = false;return;end
names = fieldnames(a);
if ~isequal(sort(names),sort(fieldnames(b))), tf = false;return;end
for k = 1:numel(names)
    name = names{k};
    if ismember(string(name),tolFields)
        if ~approx_equal(a.(name),b.(name)), tf = false;return;end
    elseif ~isequaln(a.(name),b.(name))
        tf = false;return;
    end
end
tf = true;
end

function tf = approx_equal(x,y)
if isequaln(x,y), tf = true;return;end
if ~strcmp(class(x),class(y)) || ~isequal(size(x),size(y)), tf = false;return;end
if isfloat(x) && isreal(x) && isreal(y)
    x = x(:);y = y(:);
    bothNaN = isnan(x) & isnan(y);
    bothInf = isinf(x) & isinf(y) & (sign(x)==sign(y));
    finite = isfinite(x) & isfinite(y);
    ok = bothNaN | bothInf | (finite & abs(x-y)<=1e-9+1e-9*max(abs(x),abs(y)));
    tf = all(ok);return;
end
if isstruct(x)
    names = fieldnames(x);
    if ~isequal(sort(names),sort(fieldnames(y))), tf = false;return;end
    for j = 1:numel(x)
        for k = 1:numel(names)
            if ~approx_equal(x(j).(names{k}),y(j).(names{k})), tf = false;return;end
        end
    end
    tf = true;return;
end
tf = false;
end
