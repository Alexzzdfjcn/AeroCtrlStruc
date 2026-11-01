function summary = ase_export_failure(parent, failure)
%ASE_EXPORT_FAILURE Replace success descriptions after a failed current run.
summary = struct('status',"FAIL",'nastranCalls',0, ...
    'reason',string(failure.message),'identifier',string(failure.identifier));
a = fullfile(parent,'results_analysis');
% A partial export must not leave a successful MAT object after an exception.
resultFile = fullfile(a,'ase_performance.mat');
assert(strcmpi(char(java.io.File(resultFile).getCanonicalPath()),resultFile), ...
    'ASE:OutputLink','Result MAT file redirects outside the task.');
if isfile(resultFile), delete(resultFile); end
paths = {fullfile(a,'analysis_summary.json'),fullfile(parent,'任务说明.txt'), ...
    fullfile(a,'文件说明.txt'),fullfile(a,'performance_report.md')};
for k = 1:numel(paths)
    fid = fopen(paths{k},'w','n','UTF-8'); assert(fid>=0,'ASE:Write','Cannot write failure state.');
    clean = onCleanup(@()fclose(fid));
    if k==1
        fprintf(fid,'%s\n',jsonencode(summary,PrettyPrint=true));
    else
        fprintf(fid,'当前MATLAB ASE性能任务：FAIL。Nastran调用数：0。\n原因：%s\n仅当前摘要与失败说明有效，不采用旧表图证明成功。\n',failure.message);
    end
    clear clean
end
end
