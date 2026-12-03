function cleanup = temporarySimulinkCache()
%TEMPORARYSIMULINKCACHE Isolate generated files until the owner leaves scope.
% Keep the returned onCleanup object alive for the whole simulation. Nested
% calls restore the preceding cache configuration before removing their files.
config = Simulink.fileGenControl('getConfig');
cache = tempname;
mkdir(cache);
cleanup = onCleanup(@()restoreCache(config,cache));
Simulink.fileGenControl('set','CacheFolder',cache,'CodeGenFolder',cache,'createDir',true);
end

function restoreCache(config,cache)
Simulink.fileGenControl('setConfig','config',config);
target = char(java.io.File(cache).getCanonicalPath());
temporary = char(java.io.File(tempdir).getCanonicalPath());
assert(strcmpi(fileparts(target),temporary) && ~strcmpi(target,temporary), ...
    'AeroCtrlStruc:TemporaryPath','Cache cleanup must stay directly inside tempdir.');
if isfolder(target), rmdir(target,'s'); end
end
