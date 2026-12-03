function results = runtests_aeroctrlstruc()
%RUNTESTS_AEROCTRLSTRUC Run isolated regressions and parse all MATLAB sources.
originalPath = path;
cleanup = onCleanup(@()path(originalPath));
setup_aeroctrlstruc();
project = fileparts(fileparts(mfilename('fullpath')));
results = runtests(fullfile(project,'tests','matlab'));
assert(all([results.Passed]) && ~any([results.Incomplete]), ...
    'AeroCtrlStruc:TestsFailed','MATLAB regression failed.');
files = [dir(fullfile(project,'matlab','**','*.m')); ...
    dir(fullfile(project,'tests','matlab','**','*.m'))];
for k = 1:numel(files)
    file = fullfile(files(k).folder,files(k).name);
    issues = checkcode(file,'-id');
    assert(~any(strcmp({issues.id},'PARSE')), ...
        'AeroCtrlStruc:Parse','MATLAB parse error in %s.',file);
end
fprintf('MATLAB regression: %d tests passed; %d source files parsed.\n',numel(results),numel(files));
end
