function summary = run_current_ase_performance(configFile)
%RUN_CURRENT_ASE_PERFORMANCE Read-only MATLAB evaluation, zero Nastran calls.
project = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<1, configFile = fullfile(project,'project_config_ase_performance_matlab.json'); end
cfg = jsondecode(fileread(configFile));
assert(string(cfg.output_dir)=="output/MA37_current_15km_ase_performance_matlab", ...
    'ASE:FixedDirectory','Use the fixed, independent performance task directory.');
parent = fullfile(project,cfg.output_dir); source = fullfile(project,cfg.source_dir);
expected = fullfile(char(java.io.File(project).getCanonicalPath()),'output','MA37_current_15km_ase_performance_matlab');
assert(strcmpi(char(java.io.File(parent).getCanonicalPath()),expected), ...
    'ASE:FixedDirectory','Output directory redirects outside the fixed task.');
analysis = ase_prepare_output(parent,source);
summary = struct('status',"RUNNING",'nastranCalls',0);
writeSummary();
try
    sourceFiles = {'analysis_summary.json','ase_state_space.mat','state_space_poles.csv', ...
        'native_pole_comparison.csv','state_index.csv','input_output_index.csv'};
    before = cellfun(@(name)dir(fullfile(source,name)),sourceFiles,'UniformOutput',false);
    [model,provenance] = ase_load_current(source);
    controller = []; measured = 1:size(model.C,1); gust = [];
    if strlength(string(cfg.controller_file))>0
        input = load(fullfile(project,cfg.controller_file)); controller = input.K; measured = input.measuredOutputs;
    end
    if strlength(string(cfg.gust_file))>0
        input = load(fullfile(project,cfg.gust_file)); model.Bw = input.Bw; model.Dw = input.Dw; gust = input.gust;
    end
    metrics = ase_evaluate(model,cfg.options,controller,measured,gust);
    assert(metrics.spectrum.referenceStatus=="PASS" && max(metrics.spectrum.poles.EigenResidual)<1e-10, ...
        'ASE:CurrentNumericalCheck','Current physical-pole mapping or eigen residual failed.');
    after = cellfun(@(name)dir(fullfile(source,name)),sourceFiles,'UniformOutput',false);
    for k = 1:numel(before)
        assert(isequal([before{k}.bytes,before{k}.datenum],[after{k}.bytes,after{k}.datenum]), ...
            'ASE:SourcePreservation','Source artifacts changed during analysis.');
    end
    summary = ase_export_results(parent,model,metrics,provenance,cfg.options);
    summary.sourcePreservationStatus = "PASS"; writeSummary();
    save(fullfile(analysis,'ase_performance.mat'),'summary','-append');
    fprintf('MATLAB ASE performance: %s; sigmaMax=%.10g; zetaMinElastic=%.10g; Nastran calls=0\n', ...
        summary.status,summary.sigmaMaxPerS,summary.zetaMinElastic);
catch failure
    summary = ase_export_failure(parent,failure); rethrow(failure)
end
    function writeSummary()
        fid = fopen(fullfile(analysis,'analysis_summary.json'),'w','n','UTF-8');
        assert(fid>=0,'ASE:Write','Cannot write task status.');
        clean = onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',jsonencode(summary,PrettyPrint=true));
    end
end
