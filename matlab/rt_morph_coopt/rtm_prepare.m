function model = rtm_prepare(o)
%RTM_PREPARE Reuse only an input- and implementation-matched surrogate cache.
d=rtm_data(o); folder=fileparts(mfilename('fullpath'));
addpath(fullfile(o.project,'matlab','rigid6dof'));
names=["rtm_fit.m","rtm_regression.m","rtm_data.m"]; implementation="";
for name=names, implementation=implementation+string(fileread(fullfile(folder,name))); end
file=fullfile(o.output_dir,'rtm_surrogates.mat');
if isfile(file)
    s=load(file,'model','implementation');
    if isequal(s.implementation,implementation) && isequaln(s.model.data.low,d.low) ...
            && isequaln(s.model.data.high,d.high) && isequaln(s.model.data.geometry,d.geometry) ...
            && isequaln(s.model.data.baseline,d.baseline) && isequaln(s.model.data.statuses,d.statuses) ...
            && isfield(s.model,'selected_branch') ...
            && isequal(s.model.data.options.allow_direct_hf_competition,o.allow_direct_hf_competition)
        model=s.model; model.data=d; fprintf('RTM reused matching surrogate cache\n'); return;
    end
end
model=rtm_fit(d);
if ~isfolder(o.output_dir), mkdir(o.output_dir); end
save(file,'model','implementation','-v7');
end
