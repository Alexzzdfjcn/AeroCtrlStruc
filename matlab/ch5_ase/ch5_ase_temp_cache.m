function [cleanup, cacheDir] = ch5_ase_temp_cache(scratchRoot)
%CH5_ASE_TEMP_CACHE Isolate Simulink/MATLAB cache off the C: drive.
%   [cleanup, cacheDir] = CH5_ASE_TEMP_CACHE(scratchRoot) sets Simulink
%   CacheFolder and CodeGenFolder inside <scratchRoot>/tmp/simulink_cache
%   and restores/removes the temporary subfolder on scope exit.
if nargin < 1 || strlength(string(scratchRoot)) == 0
    scratchRoot = getenv('CH5_ASE_SCRATCH_ROOT');
end
if strlength(string(scratchRoot)) == 0
    scratchRoot = 'D:/SCRATCH/MA37B_Ch5_ASE';
end
rootText = char(string(scratchRoot));
assert(~strncmpi(strtrim(rootText), 'C:', 2), ...
    'Ch5ASE:TempOnCDrive', ...
    'Scratch/temp root must not reside on C: drive: %s', rootText);

baseTmp = fullfile(rootText, 'tmp');
if ~isfolder(baseTmp), mkdir(baseTmp); end
simRoot = fullfile(baseTmp, 'simulink_cache');
if ~isfolder(simRoot), mkdir(simRoot); end

setenv('TEMP', baseTmp);
setenv('TMP', baseTmp);
setenv('TMPDIR', baseTmp);

tag = sprintf('sl_%s_%06d', datestr(now, 'yyyymmdd_HHMMSS_FFF'), randi(999999)); %#ok<TNOW1,DATST>
cacheDir = fullfile(simRoot, tag);
mkdir(cacheDir);

hasSimulink = license('test', 'Simulink') && exist('Simulink.fileGenControl', 'class') > 0;
if hasSimulink
    prevCfg = Simulink.fileGenControl('getConfig');
    Simulink.fileGenControl('set', 'CacheFolder', cacheDir, 'CodeGenFolder', cacheDir, 'createDir', true);
    cleanup = onCleanup(@() restoreAll(prevCfg, cacheDir, simRoot, true));
else
    cleanup = onCleanup(@() restoreAll([], cacheDir, simRoot, false));
end
end

function restoreAll(prevCfg, cacheDir, simRoot, hasSimulink)
if hasSimulink
    try
        Simulink.fileGenControl('setConfig', 'config', prevCfg);
    catch
    end
end
target = char(java.io.File(cacheDir).getCanonicalPath());
parent = char(java.io.File(simRoot).getCanonicalPath());
if strcmpi(fileparts(target), parent) && ~strcmpi(target, parent) && isfolder(target)
    try
        rmdir(target, 's');
    catch
    end
end
end
