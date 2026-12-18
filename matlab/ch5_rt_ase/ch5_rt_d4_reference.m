function references = ch5_rt_d4_reference(configPath,shapeName,options)
%CH5_RT_D4_REFERENCE Own hardware, exact calibrated rigid aero and multistart trim.
arguments
    configPath (1,1) string
    shapeName (1,1) string
    options.RequireModal (1,1) logical = true
end
info = dir(configPath);assert(isscalar(info));configPath = string(fullfile(info.folder,info.name));
config = jsondecode(fileread(configPath));
scratchRoot = strrep(char(config.local_scratch),'\','/');
if ispc
    assert(strcmpi(scratchRoot,'D:/SCRATCH/MA37B_RT_Ch5_ASE'));
else
    assert(strcmp(scratchRoot,'/tmp/panx_ch5_rt_scratch'));
end
scratch = fullfile(config.local_scratch,'tmp');if ~isfolder(scratch), mkdir(scratch);end
setenv('TMP',scratch);setenv('TEMP',scratch);setenv('TMPDIR',scratch);
assert(~isempty(regexp(shapeName,'^(M00_ref|M\d{2}|PF_D_star|PM_D_star_Ma(0p6|1p4|4p0|8p0|12p0)|BND_\w+)$','once')));
root = fullfile(fileparts(configPath),'output/MA37B_RT_Ch5_ASE');
lock = jsondecode(fileread(fullfile(root,'m3_hardware_screening/results_analysis/selected_d3_hardware.json')));
assert(string(lock.selected_candidate)=="D3_04" && isequal(lock.x_s_D_star(:)',[1.0543 .5186 1.0091 1.5]) && lock.x_w_D_star_m==8.457);
folder = fullfile(root,'m4_morph_coopt',shapeName);analysis = fullfile(folder,'results_analysis');
meta = jsondecode(fileread(fullfile(folder,'shape_metadata.json')));
hardware = jsondecode(fileread(fullfile(folder,'hardware_mass_properties.json')));
assert(all(meta.x_m(:)'>=[-40 -15 0]) && all(meta.x_m(:)'<=[40 15 2500]));
assert(isequal(hardware.x_s(:),lock.x_s_D_star(:)) && hardware.x_w_m==lock.x_w_D_star_m);
if options.RequireModal
    basis = load(fullfile(analysis,'modal_basis.mat'));
    assert(basis.native_basis_valid && basis.wrbm_native_valid,'Ch5RT:Native','Own basis must pass.');
    assert(abs(basis.total_mass_kg/hardware.total_mass_kg-1)<1e-6 && ...
        norm(basis.cg_basic_m(:)-hardware.cg_total_basic_m(:))<1e-6 && ...
        norm(basis.I_frd_kg_m2-hardware.I_total_frd_kg_m2,'fro')/norm(hardware.I_total_frd_kg_m2,'fro')<1e-6, ...
        'Ch5RT:Mass','Own modal and hardware mass contracts differ.');
end
main = fullfile(fileparts(config.ch4_root),'AeroCtrlStruc');
addpath(fullfile(main,'matlab/rt_morph_coopt'),fullfile(main,'matlab/rigid6dof'),fullfile(config.ch4_root,'matlab/ch4_static'));
loaded = load(fullfile(main,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'),'model');
model = loaded.model;[Y,~,cy] = rtm_predict(model,meta.x_m(:)',"smooth");
handoff = jsondecode(fileread(config.handoff));seed = handoff.strategies.M00_ref_on_S.per_mach;
surrFile = fullfile(config.ch4_root,'output/MA37B_RT_Ch4_Static_Aeroelastic/step5_doe_7d/ch4_static_surrogate.mat');
surr = [];if isfile(surrFile), surr = load(surrFile);end
references = cell(1,5);records = cell(1,5);
for k = 1:5
    condition = config.conditions(k);origin = [Y(2) cy Y(3)];
    [aero,even] = rtm_aero(Y(12+(k-1)*21+(1:21)),Y,hardware.cg_total_basic_m(:)'-origin);
    aero = reshape(aero,6,6);I = hardware.I_total_frd_kg_m2;
    P = struct('mass',hardware.total_mass_kg,'g',9.80665,'nz',condition.n_z,'speed',condition.speed_m_s, ...
        'qS',condition.q_nom_Pa*Y(4),'scale',[Y(6);Y(5);Y(6)],'I',I,'invI',I\eye(3), ...
        'C0',aero(:,1)-aero(:,2)*model.data.alpha(k),'angleGain',aero(:,2:3), ...
        'controlGain',aero(:,4:6),'rudderEvenGain',even(:),'mach',condition.mach);
    trim = solve_trim(P,seed(k));lin = rtm_linearize(P,trim);
    rigid = struct('A',lin.A,'B',lin.B,'mass',P.mass,'I',I,'speed',P.speed,'mach',P.mach, ...
        'trim_x',trim.x,'trim_deg',rad2deg(trim.u),'rhs',@(x,u) rtm_rhs(x,u,P),'P',P);
    [~,c] = rtm_rhs(trim.x,trim.u,P);a = trim.x(1);ca = P.angleGain(:,1);
    CL = c(1)*sin(a)-c(3)*cos(a);CD = -c(1)*cos(a)-c(3)*sin(a);
    CLalpha = ca(1)*sin(a)+c(1)*cos(a)-ca(3)*cos(a)+c(3)*sin(a);
    CLde = P.controlGain(1,1)*sin(a)-P.controlGain(3,1)*cos(a);
    LD = CL/CD;KA = LD/model.data.referenceLD(k);
    metrics = struct('SM',-ca(5)/CLalpha,'Cn_beta_dyn', ...
        P.angleGain(6,2)*cos(a)-I(3,3)/I(1,1)*P.angleGain(4,2)*sin(a), ...
        'LCDP',P.angleGain(6,2)-P.angleGain(4,2)*P.controlGain(6,2)/P.controlGain(4,2));
    eta = [1 1 1];staticP = P;etaSource = "UNITY_FALLBACK";
    if ~isempty(surr)
        mass = struct('bare_mass_kg',hardware.bare_mass_kg,'total_mass_kg',hardware.total_mass_kg, ...
            'cg_bare_basic',hardware.cg_bare_basic_m(:),'cg_total_basic',hardware.cg_total_basic_m(:), ...
            'I_total_frd',hardware.I_total_frd_kg_m2);
        [staticP,~,~,si] = ch4_static_query(model,surr,meta.x_m(:)',hardware.x_s(:)',hardware.x_w_m,k,1,struct('nativeMass',mass));
        eta = [si.eta_de si.eta_da si.eta_dr];etaSource = "CH4_STATIC_SURROGATE";
    end
    references{k} = struct('case_name',shapeName,'mach',P.mach,'x_m',meta.x_m,'machs',meta.machs, ...
        'rigid',rigid,'weights',seed(k).weights(:)','K',seed(k).K_3_by_8,'condition',condition, ...
        'static_P',staticP,'static_metrics',metrics,'eta_delta',eta,'K_A_mach',KA,'L_over_D',LD);
    records{k} = struct('mach',P.mach,'trim_alpha_deg',rad2deg(a),'trim_deg',rad2deg(trim.u(:))', ...
        'trim_residual',trim.rhs_residual,'aero_origin_basic_m',origin,'cg_basic_m',hardware.cg_total_basic_m, ...
        'sref_m2',Y(4),'cref_m',Y(5),'bref_m',Y(6),'CL_alpha',CLalpha,'CL_de',CLde, ...
        'K_A_mach',KA,'L_over_D',LD,'eta_delta',eta,'eta_source',etaSource,'static_metrics',metrics);
end
if ~isfolder(analysis), mkdir(analysis);end
fid = fopen(fullfile(analysis,'hardware_rigid_reference.json'),'w','n','UTF-8');assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));fprintf(fid,'%s\n',jsonencode(records,PrettyPrint=true));
end

function trim = solve_trim(P,seed)
starts = [seed.native_trim_alpha_deg 0 seed.native_trim_elevator_deg 0 0; ...
    -10 0 0 0 0;0 0 0 0 0;10 0 -10 0 0;25 0 -10 0 0;40 0 -20 0 0;60 0 0 0 0];
best = [];bestScore = Inf;
for start = 1:size(starts,1)
    y = deg2rad(starts(start,:)');
    for iteration = 1:60
        residual = balance(y,P);if norm(residual,inf)<1e-12, break;end
        J = zeros(5);
        for j = 1:5
            step = zeros(5,1);step(j) = 1e-5;
            J(:,j) = (balance(y+step,P)-balance(y-step,P))/2e-5;
        end
        if rcond(J)<1e-13, break;end
        delta = J\residual;fraction = 1;
        while norm(balance(y-fraction*delta,P))>norm(residual) && fraction>1/1024
            fraction = fraction/2;
        end
        y = y-fraction*delta;
        if any(~isfinite(y)) || any(abs(y)>pi), break;end
    end
    x = [y(1);0;0;0;0;y(2)];u = y(3:5);err = norm(rtm_rhs(x,u,P),inf);
    score = abs(y(1)-deg2rad(seed.native_trim_alpha_deg))+.1*norm(u);
    if err<1e-8 && y(1)>deg2rad(-30) && y(1)<deg2rad(70) && score<bestScore
        best = struct('x',x,'u',u,'rhs_residual',err);bestScore = score;
    end
end
assert(~isempty(best),'Ch5RT:Trim','No exact unpowered rigid trim found.');trim = best;
end

function residual = balance(y,P)
a = y(1);phi = y(2);u = y(3:5);
c = P.C0+P.angleGain*[a;0]+P.controlGain*u+P.rudderEvenGain*u(3)^2/deg2rad(15);
weight = P.mass*P.nz*P.g/P.qS;
residual = [c(3)*cos(a)-c(1)*sin(a)+weight*(sin(a)^2+cos(phi)*cos(a)^2); ...
    c(2)+weight*sin(phi)*cos(a);c(4:6)];
end
