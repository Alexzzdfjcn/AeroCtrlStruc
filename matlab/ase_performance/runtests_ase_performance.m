function results = runtests_ase_performance
%RUNTESTS_ASE_PERFORMANCE Analytical regression tests; no native solver calls.
project = fileparts(fileparts(fileparts(mfilename('fullpath'))));
results = runtests(fullfile(project,'tests','matlab','test_ase_performance.m'));
assert(all([results.Passed]) && ~any([results.Incomplete]),'ASE:TestsFailed','MATLAB ASE regression failed.');
fprintf('ASE MATLAB regression: %d tests passed.\n',numel(results));
files = dir(fullfile(fileparts(mfilename('fullpath')),'*.m'));
errors = 0;
for k = 1:numel(files)
    issues = checkcode(fullfile(files(k).folder,files(k).name),'-id');
    for j = 1:numel(issues)
        fprintf('CHECKCODE %s:%d %s %s\n',files(k).name,issues(j).line,issues(j).id,issues(j).message);
        errors = errors+strcmp(issues(j).id,'PARSE');
    end
end
assert(errors==0,'ASE:Parse','MATLAB parse errors found.');
end
