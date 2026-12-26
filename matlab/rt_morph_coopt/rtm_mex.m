function [kernel,info] = rtm_mex(action)
%MORPH_CH3_RK4_MEX Load/build the source-hash cache outside the repository.
% No arguments/'load' initializes once; 'status' reports without compiling.
% Compiler absence, failed build or failed binary load silently select fallback.
if nargin==0, action="load"; end
persistent initialized cachedKernel state
if isempty(initialized)
    initialized=false; cachedKernel=[];
    state=struct('backend',"PURE_MATLAB_FALLBACK",'cache_dir',"",'source_sha256',"", ...
        'openmp',false,'max_threads',1,'fallback_reason',"NOT_INITIALIZED");
end
if action=="status", kernel=cachedKernel; info=state; return; end
assert(action=="load");
if ~initialized
    initialized=true;
    try
        code=rtm_rk4_source;
        hexKey=rtm_sha256(uint8(code));
        folder=fullfile(tempdir,'rt_morph_ch3_mex',hexKey(1:24)); name=['rtm_base_rk4_' hexKey(1:16)];
        state.cache_dir=string(folder); state.source_sha256=string(hexKey);
        binary=fullfile(folder,[name '.' mexext]);
        if ~isfile(binary)
            compiler=mex.getCompilerConfigurations('C');
            if isempty(compiler), state.fallback_reason="NO_C_COMPILER"; info=state; kernel=[]; return; end
            if ~isfolder(folder), mkdir(folder); end
            filename=fullfile(folder,'rk4_kernel.c');
            fid=fopen(filename,'w','n','UTF-8'); assert(fid>=0,'MorphCh3:MexSource','Cannot write temporary C source.');
            cleanup=onCleanup(@()fclose(fid)); fprintf(fid,'%s',code); clear cleanup
            previous=pwd; cd(folder); restore=onCleanup(@()cd(previous));
            common={'-silent','-O','-R2018a','-outdir',folder,'-output',name}; %#ok<NASGU> used by evalc
            microsoft=contains(string(compiler(1).Name),"Microsoft");
            if microsoft
                try
                    evalc('mex(common{:},''COMPFLAGS=$COMPFLAGS /std:c11 /fp:precise /openmp'',filename);');
                catch exception
                    state.openmp_build_error=string(exception.message);
                    evalc('mex(common{:},''COMPFLAGS=$COMPFLAGS /std:c11 /fp:precise'',filename);');
                end
            else
                try
                    evalc('mex(common{:},''CFLAGS=$CFLAGS -std=c11 -fopenmp'',''LDFLAGS=$LDFLAGS -fopenmp'',filename);');
                catch exception
                    state.openmp_build_error=string(exception.message);
                    evalc('mex(common{:},filename);');
                end
            end
            clear restore
        end
        addpath(folder); cachedKernel=str2func(name); capabilities=cachedKernel();
        state.openmp=capabilities(1)>0; state.max_threads=8;
        state.backend="MEX_C_TEMPDIR"; state.fallback_reason="";
    catch exception
        cachedKernel=[]; state.fallback_reason=string(exception.identifier);
    end
end
if ~isempty(cachedKernel) && ~contains([path pathsep],[char(state.cache_dir) pathsep])
    addpath(char(state.cache_dir));
end
kernel=cachedKernel; info=state;
end
