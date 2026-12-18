function references = ch5_rt_hardware_reference(configPath,candidateId,options)
%CH5_RT_HARDWARE_REFERENCE Exact rigid aero transfer and trim for D3 hardware.
arguments
    configPath (1,1) string
    candidateId (1,1) string
    options.Geom (1,1) string {mustBeMember(options.Geom,["M00","PF_S_star"])} = "M00"
end
configPath = string(fullfile_absolute(configPath));
config = jsondecode(fileread(configPath));
scratchRoot = strrep(char(config.local_scratch),'\','/');
if ispc
    assert(strcmpi(scratchRoot,'D:/SCRATCH/MA37B_RT_Ch5_ASE'));
else
    assert(strcmp(scratchRoot,'/tmp/panx_ch5_rt_scratch'));
end
scratch = fullfile(config.local_scratch,'tmp');
if ~isfolder(scratch)
    mkdir(scratch);
end
setenv('TEMP',scratch);setenv('TMP',scratch);setenv('TMPDIR',scratch);
root = fileparts(configPath);
if isfield(config,'m3_output_dir')
    output = fullfile(root,config.m3_output_dir);
else
    output = fullfile(root,'output/MA37B_RT_Ch5_ASE/m3_hardware_screening');
end
assert(any(candidateId==compose("D3_%02d",1:10)),'Ch5RT:Hardware','Unknown candidate.');
caseName = candidateId;
if options.Geom=="PF_S_star"
    caseName = candidateId+"_PF_S_star";
end
folder = fullfile(output,caseName);
hardware = jsondecode(fileread(fullfile(folder,'hardware_mass_properties.json')));
assert(string(hardware.geom)==options.Geom && string(hardware.candidate_id)==candidateId);
basis = load(fullfile(folder,'results_analysis/modal_basis.mat'));
assert(basis.native_basis_valid && basis.wrbm_native_valid,'Ch5RT:Native','Own modal basis and WRBM must pass.');
assert(abs(basis.total_mass_kg/hardware.total_mass_kg-1)<1e-6 && ...
    norm(basis.cg_basic_m(:)-hardware.cg_total_basic_m(:))<1e-6 && ...
    norm(basis.I_frd_kg_m2-hardware.I_total_frd_kg_m2,'fro')/norm(hardware.I_total_frd_kg_m2,'fro')<1e-6, ...
    'Ch5RT:Mass','Hardware truth and modal packet disagree.');
mainRoot = fullfile(fileparts(config.ch4_root),'AeroCtrlStruc');
addpath(fullfile(mainRoot,'matlab/rt_morph_coopt'),fullfile(mainRoot,'matlab/rigid6dof'));
handoff = jsondecode(fileread(config.handoff));
if options.Geom=="M00"
    loaded = load(fullfile(mainRoot,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'),'model');
    ch3 = loaded.model;
    [Y,~,cy] = rtm_predict(ch3,[0 0 0],"smooth");
    inherited = handoff.strategies.M00_ref_on_S.per_mach;
else
    native = jsondecode(fileread(fullfile(config.ch4_root, ...
        'output/MA37B_RT_Ch4_Static_Aeroelastic/step9_aero_backsub/results_analysis/step9_stage_b_matlab_input.json')));
    inherited = handoff.strategies.P_F_S_star_knee.per_mach;
end
references = cell(1,5);
records = cell(1,5);
for k = 1:5
    condition = config.conditions(k);
    if options.Geom=="M00"
        origin = [Y(2) cy Y(3)];
        [aero,even] = rtm_aero(Y(12+(k-1)*21+(1:21)),Y,hardware.cg_total_basic_m(:)'-origin);
        alpha0 = ch3.data.alpha(k);scale = [Y(4) Y(5) Y(6)];
    else
        ix = find(string({native.cases.config_name})=="PF_S_star" & abs([native.cases.Mach]-condition.mach)<1e-8);
        assert(isscalar(ix));e = native.cases(ix);
        origin = e.moment_origin_basic_m(:)';
        sizes = [e.bare_mass_kg origin(1) origin(3) e.sref_m2 e.cref_m e.bref_m zeros(1,6)];
        [aero,even] = rtm_aero(e.native_aero(:)',sizes,hardware.cg_total_basic_m(:)'-origin);
        alpha0 = deg2rad(e.alpha_ref_deg);scale = [e.sref_m2 e.cref_m e.bref_m];
    end
    aero = reshape(aero,6,6);I = hardware.I_total_frd_kg_m2;
    P = struct('mass',hardware.total_mass_kg,'g',9.80665,'nz',condition.n_z,'speed',condition.speed_m_s, ...
        'qS',condition.q_nom_Pa*scale(1),'scale',[scale(3);scale(2);scale(3)],'I',I,'invI',I\eye(3), ...
        'C0',aero(:,1)-aero(:,2)*alpha0,'angleGain',aero(:,2:3),'controlGain',aero(:,4:6), ...
        'rudderEvenGain',even(:),'mach',condition.mach);
    trim = rtm_trim(P,inherited(k));
    linear = rtm_linearize(P,trim);
    rigid = struct('A',linear.A,'B',linear.B,'mass',P.mass,'I',I,'speed',P.speed,'mach',P.mach, ...
        'trim_x',trim.x,'trim_deg',rad2deg(trim.u),'rhs',@(x,u) rtm_rhs(x,u,P),'P',P);
    [~,c] = rtm_rhs(trim.x,trim.u,P);a = trim.x(1);ca = P.angleGain(:,1);
    liftSlope = ca(1)*sin(a)+c(1)*cos(a)-ca(3)*cos(a)+c(3)*sin(a);
    metrics = struct('SM',-ca(5)/liftSlope,'Cn_beta_dyn', ...
        P.angleGain(6,2)*cos(a)-I(3,3)/I(1,1)*P.angleGain(4,2)*sin(a), ...
        'LCDP',P.angleGain(6,2)-P.angleGain(4,2)*P.controlGain(6,2)/P.controlGain(4,2));
    references{k} = struct('case_name',caseName,'candidate_id',candidateId,'geom',options.Geom,'mach',P.mach, ...
        'rigid',rigid,'weights',inherited(k).weights(:)','K',inherited(k).K_3_by_8, ...
        'condition',condition,'static_P',P,'static_metrics',metrics,'eta_delta',[1 1 1]);
    records{k} = struct('mach',P.mach,'trim_alpha_deg',rad2deg(a),'trim_deg',rad2deg(trim.u), ...
        'trim_residual',trim.rhs_residual,'aero_origin_basic_m',origin,'cg_basic_m',hardware.cg_total_basic_m, ...
        'SM',metrics.SM,'Cn_beta_dyn',metrics.Cn_beta_dyn,'LCDP',metrics.LCDP);
end
fid = fopen(fullfile(folder,'results_analysis/hardware_rigid_reference.json'),'w','n','UTF-8');
assert(fid>=0);cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(records,PrettyPrint=true));
end

function trim = rtm_trim(P,seed)
% Five frozen-point balance equations with beta=0; no optimization toolbox.
y = [deg2rad(seed.native_trim_alpha_deg);0;deg2rad(seed.native_trim_elevator_deg);0;0];
for iteration = 1:40
    residual = balance(y,P);
    if norm(residual,inf)<1e-12
        break
    end
    J = zeros(5);
    for j = 1:5
        step = zeros(5,1);step(j) = 1e-5;
        J(:,j) = (balance(y+step,P)-balance(y-step,P))/(2e-5);
    end
    assert(rcond(J)>1e-12,'Ch5RT:Trim','Singular rigid trim Jacobian.');
    delta = J\residual;fraction = 1;
    while norm(balance(y-fraction*delta,P))>norm(residual) && fraction>1/1024
        fraction = fraction/2;
    end
    y = y-fraction*delta;
end
trim = struct('x',[y(1);0;0;0;0;y(2)],'u',y(3:5));
trim.rhs_residual = norm(rtm_rhs(trim.x,trim.u,P),inf);
assert(trim.rhs_residual<1e-8,'Ch5RT:Trim','Candidate rigid trim did not close.');
end

function residual = balance(y,P)
a = y(1);phi = y(2);u = y(3:5);
c = P.C0+P.angleGain*[a;0]+P.controlGain*u+P.rudderEvenGain*u(3)^2/deg2rad(15);
weight = P.mass*P.nz*P.g/P.qS;
residual = [c(3)*cos(a)-c(1)*sin(a)+weight*(sin(a)^2+cos(phi)*cos(a)^2); ...
            c(2)+weight*sin(phi)*cos(a);c(4:6)];
end

function path = fullfile_absolute(path)
if ~isfile(path)
    error('Ch5RT:Config','Missing configuration file.');
end
info = dir(path);assert(isscalar(info));path = fullfile(info.folder,info.name);
end
