function summary = run_rt_morph_ch3_coopt(options)
%RUN_RT_MORPH_CH3_COOPT Complete deterministic Chapter 3 RT R4-R7 calculation.
if nargin==0, options=struct; end
o=rtm_options(options); started=tic; threads=maxNumCompThreads(1);
cleanup=onCleanup(@()maxNumCompThreads(threads));
if ~isfolder(o.output_dir), mkdir(o.output_dir); end
model=rtm_prepare(o); model.data.options=o;
fprintf('RTM independent geometry-level holdout replay\n'); holdout=rtm_holdout(model);
fprintf('RTM production co-optimization\n'); optimization=rtm_optimize(model);
optimization=rtm_polish(model,optimization);
optimization=rtm_polish(model,optimization);
summary=rtm_export(model,optimization,holdout,toc(started));
end
