function report = verify_morph_ch3_coopt
%VERIFY_MORPH_CH3_COOPT 静态分析、全部单测/完整冒烟及既有回归，无参数。
% 结果仅写入tempdir，返回计数、状态与核验目录report。MATLAB R2026b调用：
% addpath('matlab/morph_coopt'); report=verify_morph_ch3_coopt;
folder=fileparts(mfilename('fullpath')); project=fileparts(fileparts(folder)); addpath(folder);
out=tempname; mkdir(out); logFile=fullfile(out,'verification.log');
diary(logFile); logCleanup=onCleanup(@()diary('off'));
files=dir(fullfile(folder,'*.m')); warnings=0;
for j=1:numel(files)
    issues=checkcode(fullfile(files(j).folder,files(j).name),'-id'); warnings=warnings+numel(issues);
    for k=1:numel(issues), fprintf('%s:%d %s %s\n',files(j).name,issues(k).line,issues(k).id,issues(k).message); end
end
assert(warnings==0,'MorphCh3:Checkcode','New MATLAB files must have zero checkcode warnings.');
started=tic; results=runtests(fullfile(folder,'test_morph_ch3_coopt.m'));
addpath(fullfile(project,'matlab/rigid6dof'));
verify_unpowered_piecewise_xns_xc_diagnosis(project,out);
legacy=jsondecode(fileread(fullfile(out,'verification_checks.json')));
report=struct('status',"PASSED",'matlab_version',version,'checkcode_files',numel(files), ...
    'checkcode_warnings',warnings,'tests',numel(results),'passed',sum([results.Passed]), ...
    'failed',sum([results.Failed]),'incomplete',sum([results.Incomplete]), ...
    'legacy',legacy,'elapsed_s',toc(started),'verification_dir',out,'external_solver_calls',0);
clear logCleanup
transcript=fileread(logFile); location=regexp(transcript,'MORPH_CH3_TEST_OUTPUT ([^\r\n]+)','tokens','once');
if ~isempty(location)
    report.unit_output_dir=location{1};
    names=["rk4_metrics","engine_metrics","ma12_tracking","smoke_metrics"];
    for j=1:numel(names)
        file=fullfile(location{1},names(j)+".json");
        if isfile(file), report.(names(j))=jsondecode(fileread(file)); end
    end
end
[~,report.rk4]=morph_ch3_rk4_mex("status");
if ~all([results.Passed]), report.status="FAILED"; end
fid=fopen(fullfile(out,'morph_ch3_verification.json'),'w','n','UTF-8'); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(report,'PrettyPrint',true)); disp(report);
assert(all([results.Passed]),'MorphCh3:Verification','New unit or complete smoke checks failed.');
end
