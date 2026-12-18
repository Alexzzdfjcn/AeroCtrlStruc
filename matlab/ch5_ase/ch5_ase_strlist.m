function out = ch5_ase_strlist(raw)
%CH5_ASE_STRLIST Normalize char/cell/nested-cell/string arrays from scipy savemat.
if isstring(raw)
    out = strtrim(raw(:));
elseif ischar(raw)
    out = strtrim(string(cellstr(raw)));
elseif iscell(raw)
    flat = raw(:);
    out = strings(numel(flat), 1);
    for k = 1:numel(flat)
        item = flat{k};
        while iscell(item) && ~isempty(item)
            item = item{1};
        end
        out(k) = strtrim(string(item));
    end
else
    out = strtrim(string(raw(:)));
end
end
