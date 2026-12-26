function out = ch4_verify_native_backsub(mode, jsonPath, outJsonPath, trajCsvPath)
%CH4_VERIFY_NATIVE_BACKSUB Offline RT parity or native-increment MATLAB replay.
% Required: mode (check_surrogate/replay_native), input JSON, output JSON.
% Optional trajCsvPath defaults to ''; replay writes pitch/roll 14-state CSV.
% JSON may override surr_file and ch3_mat (absolute or relative to pwd).
% check_surrogate requires X_m Nx3, X_s Nx4, x_ns scalar/Nx1, Y_py Nx226.
% replay_native requires strategies.<name>.per_mach: Mach, x_m (1x3),
% total_mass_kg, cg_total_basic_m (3), I_total_frd (3x3), five dC_el_* (6),
% and weights or x_c (8 positive weights). x_ns_m defaults to Ch3 station.
% Native increments must already reference the supplied native total CG.
% Optional scalar eta_dr_caero enables ratio fusion of shielded rigid dr;
% eta_dr_roll_caero (preferred) or eta_dr_roll overrides its roll ratio.
% Without eta_dr_caero, legacy additive dC_el_dr is retained.
% allow_native_edge_retune: optional scalar logical, default false. Entry-level
% value overrides top-level input. Supplied weights are always replayed first.
% Opt-in failed R1 cases search frozen-native-plant log weights at +/-
% [.01 .05 .15 .30] decades around supplied and Ch3 baseline weights, within
% RT bounds [-2 -2 -2 0 -2 -2 -3 -2]..[3 4 2 4 4 2 3 3]. Prefer R1 with
% PM>=45.5 deg and GM>=6.5 dB, then minimum JC; otherwise minimum-JC R1.
% Original diagnostics and adopted weights are both exported. No solver calls.
if nargin<4, trajCsvPath=''; end
worktreeDir=fileparts(fileparts(fileparts(mfilename('fullpath'))));
mainRepoDir=worktreeDir;
if ~exist(fullfile(mainRepoDir,'matlab/rt_morph_coopt'),'dir')
    mainRepoDir='E:/Project/PanxDissertation/AeroCtrlStruc';
end
addpath(fullfile(worktreeDir,'matlab/ch4_static'));
addpath(fullfile(mainRepoDir,'matlab/rt_morph_coopt'));
addpath(fullfile(mainRepoDir,'matlab/rigid6dof'));
inp=jsondecode(fileread(jsonPath));
surrFile=fullfile(worktreeDir,'output/MA37B_RT_Ch4_Static_Aeroelastic/step5_doe_7d/ch4_static_surrogate.mat');
ch3Mat=fullfile(mainRepoDir,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat');
if isfield(inp,'surr_file'), surrFile=inp.surr_file; end
if isfield(inp,'ch3_mat'), ch3Mat=inp.ch3_mat; end
S3=load(ch3Mat,'model'); ch3Model=S3.model; surr=load(surrFile); d=ch3Model.data;
if strcmp(mode,'check_surrogate')
    [Y,mInfo]=ch4_eval_surrogate(surr,inp.X_m,inp.X_s,inp.x_ns);
    diffY=abs(Y-inp.Y_py);
    relY=diffY./max(1.0,abs(inp.Y_py));
    [maxY,worst]=max(diffY,[],'all','linear');
    [maxRelY,worstRel]=max(relY,[],'all','linear');
    [worstRow,worstCol]=ind2sub(size(Y),worst);
    [worstRelRow,worstRelCol]=ind2sub(size(Y),worstRel);
    fields=["C0","angleGain","controlGain","rudderEvenGain","cgBasic","I","LD","trim_x","trim_u","SM","Cn_beta_dynamic","LCDP","detLN"];
    errors=zeros(1,numel(fields)); points=[0 0 0;-12.5 1.2 2400];
    for j=1:2
        xm=points(j,:);
        for k=1:5
            [P3,t3,b3]=rtm_query_case(ch3Model,xm,k,"smooth");
            [P4,t4,b4]=ch4_static_query(ch3Model,surr,xm,ones(1,4),8.55,k,0);
            [Y3,~,cy]=rtm_predict(ch3Model,xm,"smooth");
            [~,P3.cgBasic]=rtm_mass(Y3,8.55,cy);
            for q=1:6
                name=fields(q); errors(q)=max(errors(q),max(abs(P3.(name)-P4.(name)),[],'all'));
            end
            vals3=[b3.LD;t3.x;t3.u;b3.SM;b3.Cn_beta_dyn;b3.LCDP;b3.detLN];
            vals4=[b4.LD;t4.x;t4.u;b4.SM;b4.Cn_beta_dynamic;b4.LCDP;b4.detLN];
            ix={1,2:7,8:10,11,12,13,14};
            for q=1:numel(ix), errors(q+6)=max(errors(q+6),max(abs(vals3(ix{q})-vals4(ix{q})))); end
            assert(t4.status=="CONVERGED");
        end
    end
    out=struct('mode',mode,'max_abs_Y_err',maxY,'max_rel_Y_err',maxRelY,'rigid_max_err',max(errors), ...
        'rigid_errors',cell2struct(num2cell(errors),cellstr(fields),2), ...
        'worst_target',string(surr.target_labels{worstCol}),'worst_point',worstRow, ...
        'worst_matlab_value',Y(worst),'worst_python_value',inp.Y_py(worst), ...
        'worst_rel_target',string(surr.target_labels{worstRelCol}),'worst_rel_point',worstRelRow, ...
        'sample0_bare_mass_kg',mInfo(1).bare_mass_kg,'passed',maxRelY<1e-10 && all(errors<1e-10));
elseif strcmp(mode,'replay_native')
    allowRetune=false;
    if isfield(inp,'allow_native_edge_retune'), allowRetune=inp.allow_native_edge_retune; end
    validateattributes(allowRetune,{'logical'},{'scalar'});
    names=fieldnames(inp.strategies); res=struct; pieces=cell(0,1);
    for si=1:numel(names)
        name=names{si}; entries=inp.strategies.(name).per_mach; rows=cell(1,numel(entries));
        for ei=1:numel(entries)
            e=entries(ei); k=find(abs(d.machs-e.Mach)<1e-6,1); assert(~isempty(k));
            xm=reshape(e.x_m,1,3);
            if isfield(e,'weights'), weights=e.weights; else, weights=e.x_c; end
            weights=reshape(weights,1,[]); validateattributes(weights,{'double'},{'numel',8,'positive','finite'});
            xns=d.x_ns_m; if isfield(e,'x_ns_m'), xns=e.x_ns_m; end
            mass=struct('bare_mass_kg',e.total_mass_kg-4000,'total_mass_kg',e.total_mass_kg, ...
                'cg_total_basic',e.cg_total_basic_m(:),'cg_bare_basic',zeros(3,1),'I_total_frd',e.I_total_frd);
            D=[e.dC_el_alpha(:),e.dC_el_beta(:),e.dC_el_de(:),e.dC_el_da(:),e.dC_el_dr(:)];
            pre=struct('nativeMass',mass,'nativeD',D,'Yel',zeros(1,226),'mInfo',mass);
            if isfield(e,'eta_dr_caero'), pre.nativeEtaDr=double(e.eta_dr_caero); end
            if isfield(e,'eta_dr_roll_caero')
                pre.nativeEtaDrRoll=double(e.eta_dr_roll_caero);
            elseif isfield(e,'eta_dr_roll')
                pre.nativeEtaDrRoll=double(e.eta_dr_roll);
            end
            [P,tr,b,info]=ch4_static_query(ch3Model,surr,xm,ones(1,4),xns,k,1,pre);
            row=b; row.weights=weights; row.trim_status=tr.status;
            row.eta_de=info.eta_de; row.eta_da=info.eta_da; row.eta_dr=info.eta_dr; row.eta_dr_roll=info.eta_dr_roll;
            row.inside_61_hull=info.inside_61_hull; row.inside_ch3_hull=info.inside_ch3_hull;
            row.R1_feasible=false; row.J_Ck=NaN; row.GM_min_db=NaN; row.PM_min_deg=NaN;
            row.control_failure="";
            row.surrogate_weights=weights; row.native_controller_retuned=false;
            row.surrogate_weights_R1_feasible=false; row.surrogate_weights_PM_min_deg=NaN;
            row.surrogate_weights_GM_min_db=NaN; row.surrogate_weights_J_Ck=NaN;
            row.native_retune_evaluations=0; row.native_retune_failed_candidates=0;
            enabled=allowRetune;
            if isfield(e,'allow_native_edge_retune'), enabled=e.allow_native_edge_retune; end
            validateattributes(enabled,{'logical'},{'scalar'});
            try
                assert(tr.status=="CONVERGED",'Ch4:NativeTrim','Native trim failed.');
                cfg=rtm_profile(d.options,e.Mach);
                linear=rtm_linearize(P,tr);
                design=rtm_lqi(linear,weights,true);
                [stats,history]=rtm_simulate(P,tr,design.K,cfg,"matlab");
                betaLimit=1.5; if e.Mach==.6, betaLimit=.99; end
                r=rtm_metrics(stats,design,betaLimit,e.Mach);
                row.surrogate_weights_R1_feasible=r.r1_pass;
                row.surrogate_weights_PM_min_deg=min(design.PM_deg);
                row.surrogate_weights_GM_min_db=min(design.GM_dB);
                row.surrogate_weights_J_Ck=r.J_Ck;
                if enabled && ~r.r1_pass
                    controller=d.baseline.control.controllers(k); namesW=string(d.baseline.control.weight_order);
                    baseline=zeros(1,8);
                    for j=1:8, baseline(j)=controller.weights.(namesW(j)); end
                    [candidate,chosen,audit]=native_edge_retune(P,tr,cfg,linear,weights,baseline,betaLimit);
                    row.native_retune_evaluations=audit.evaluations;
                    row.native_retune_failed_candidates=audit.failed;
                    if chosen.r1_pass
                        [stats,history]=rtm_simulate(P,tr,candidate.K,cfg,"matlab");
                        r=rtm_metrics(stats,candidate,betaLimit,e.Mach);
                        assert(r.r1_pass,'Ch4:RetuneReplay','Adopted controller failed MATLAB replay.');
                        design=candidate; row.weights=design.weights;
                        row.native_controller_retuned=true;
                    end
                end
                if ~isempty(trajCsvPath)
                    for trial=1:2
                        pieces{end+1,1}=trajectory(history(:,:,trial),cfg,tr,name,e.Mach,trial); %#ok<AGROW>
                    end
                end
                f=fieldnames(r); for j=1:numel(f), row.(f{j})=r.(f{j}); end
                row.K_3_by_8=design.K; row.R1_feasible=r.r1_pass;
                row.GM_min_db=min(design.GM_dB); row.PM_min_deg=min(design.PM_deg);
            catch exception
                row.control_failure=string(exception.identifier)+": "+string(exception.message);
            end
            rows{ei}=row;
        end
        % Cell-valued records also preserve diagnostics if only some cases fail.
        ka=mean(cellfun(@(r)r.LD_ratio,rows)); jc=mean(cellfun(@(r)r.J_Ck,rows));
        res.(name)=struct('K_A',ka,'J_C',jc,'min_GM_db',min(cellfun(@(r)r.GM_min_db,rows)), ...
            'min_PM_deg',min(cellfun(@(r)r.PM_min_deg,rows)), ...
            'ch3_static_all_ok',all(cellfun(@(r)r.static_feasible,rows)), ...
            'R1_all_ok',all(cellfun(@(r)r.R1_feasible,rows)),'per_mach',{rows});
    end
    if ~isempty(trajCsvPath) && ~isempty(pieces), writetable(vertcat(pieces{:}),trajCsvPath); end
    out=struct('mode',mode,'pitch_command_deg',2,'roll_command_deg',5,'duration_s',[15 15 15 20 20],'strategies',res);
else
    error('Ch4:BadMode','Unknown mode: %s',mode);
end
fid=fopen(outJsonPath,'w','n','UTF-8'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(out,'PrettyPrint',true));
end

function [selected,best,audit]=native_edge_retune(P,tr,cfg,linear,weights,baseline,betaLimit)
% Only controller weights vary; native plant, trim and physical inputs are fixed.
lower=[-2 -2 -2 0 -2 -2 -3 -2]; upper=[3 4 2 4 4 2 3 3];
centers=log10([weights;baseline]); steps=[.01 .05 .15 .30];
W=zeros(size(centers,1)*(1+16*numel(steps)),8); count=0;
for seed=1:size(centers,1)
    count=count+1; W(count,:)=centers(seed,:);
    for step=steps
        W(count+(1:16),:)=[centers(seed,:)+step*eye(8);centers(seed,:)-step*eye(8)];
        count=count+16;
    end
end
W=unique(max(lower,min(upper,W)),'rows','stable');
selected=[]; best=struct('r1_pass',false,'J_Ck',Inf); bestClean=false;
audit=struct('evaluations',0,'failed',0);
for q=1:size(W,1)
    audit.evaluations=audit.evaluations+1;
    try
        candidate=rtm_lqi(linear,10.^W(q,:),true);
        if ~candidate.margin_pass, continue; end
        stats=rtm_simulate(P,tr,candidate.K,cfg,"matlab");
        metrics=rtm_metrics(stats,candidate,betaLimit,P.mach);
        clean=min(candidate.PM_deg)>=45.5 && min(candidate.GM_dB)>=6.5;
        if metrics.r1_pass && (~best.r1_pass || clean>bestClean || (clean==bestClean && metrics.J_Ck<best.J_Ck))
            selected=candidate; best=metrics; bestClean=clean;
        end
    catch
        audit.failed=audit.failed+1;
    end
end
end

function T=trajectory(history,cfg,tr,name,mach,trial)
n=size(history,1); stride=max(1,floor(.01/cfg.dt)); ix=unique([1:stride:n,n]); t=(ix(:)-1)*cfg.dt;
T=array2table([t history(ix,:)],VariableNames=["time_s","alpha_rad","beta_rad", ...
    "p_rad_s","q_rad_s","r_rad_s","phi_rad","elevator_rad","elevator_rate_rad_s", ...
    "aileron_rad","aileron_rate_rad_s","rudder_rad","rudder_rate_rad_s", ...
    "integral_alpha_rad_s","integral_phi_rad_s"]);
T.command_fraction=rtm_command(t,cfg.profile); T.trim_alpha_rad=repmat(tr.x(1),numel(t),1);
T.trim_phi_rad=repmat(tr.x(6),numel(t),1); T.strategy=repmat(string(name),numel(t),1);
T.Mach=repmat(mach,numel(t),1); trials=["pitch","roll"]; T.trial=repmat(trials(trial),numel(t),1);
end
