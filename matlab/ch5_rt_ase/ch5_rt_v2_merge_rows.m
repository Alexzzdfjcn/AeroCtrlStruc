function rows = ch5_rt_v2_merge_rows(existing,newRows,cases,indices,controllers,appendix)
%CH5_RT_V2_MERGE_ROWS Replace whole conditions and retain manifest record order.
oldRows = existing.rows;
if isstruct(oldRows), oldRows = num2cell(oldRows); end
oldRows = reshape(oldRows,1,[]);
newRows = reshape(newRows,1,[]);
% jsondecode maps scalar null to []; restore metric nulls without changing empty lists.
for name=string(fieldnames(newRows{1}))'
    value = newRows{1}.(name);
    if ~isnumeric(value) || ~isscalar(value), continue; end
    for j=1:numel(oldRows)
        if isfield(oldRows{j},name) && isnumeric(oldRows{j}.(name)) && isempty(oldRows{j}.(name))
            oldRows{j}.(name) = NaN;
        end
    end
end
keys = string({cases.case_id})+"@"+string([cases.mach]);
assert(numel(unique(keys))==numel(keys),'Ch5V2:Merge','Duplicate manifest condition.');
oldKeys = cellfun(@(r) string(r.case_id)+"@"+string(r.mach),oldRows);
assert(all(ismember(oldKeys,keys)),'Ch5V2:Merge','Existing rows outside manifest.');
newKeys = cellfun(@(r) string(r.case_id)+"@"+string(r.mach),newRows);
commands = "pulse";
if appendix, commands = ["pulse","step"]; end
expected = strings(1,0);
for label=controllers
    for layer=["T177_2024T3","r_E_robustness"]
        for zeta=[0 .01]
            for command=commands
                expected(end+1) = label+"@"+layer+"@"+string(zeta)+"@"+command; %#ok<AGROW>
            end
        end
    end
end
rows = {};
for j=1:numel(cases)
    if ismember(j,indices)
        group = newRows(newKeys==keys(j));
    else
        group = oldRows(oldKeys==keys(j));
    end
    actual = cellfun(@(r) string(r.controller)+"@"+string(r.thermal_profile)+"@"+ ...
        string(r.zeta_s)+"@"+string(r.command_shape),group);
    assert(isequal(sort(actual),sort(expected)),'Ch5V2:Merge', ...
        'Missing, duplicate or incompatible records for %s.',keys(j));
    rows = [rows group]; %#ok<AGROW>
end
end
