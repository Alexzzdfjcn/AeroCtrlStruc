function result = verify_rt_morph_backsub
%VERIFY_RT_MORPH_BACKSUB Synthetic native dynamics and 15/20 s RK4 parity.
folder=fileparts(mfilename('fullpath')); project=fileparts(fileparts(folder));
addpath(fullfile(project,'matlab','rt_morph_coopt'));
files=dir(fullfile(folder,'*.m')); warnings=0;
for file=files', warnings=warnings+numel(checkcode(fullfile(file.folder,file.name),'-id')); end
assert(warnings==0,'RTMB:Checkcode','Code Analyzer warnings: %d',warnings);
P=struct('mass',35665.30723232659,'g',9.80665,'nz',1,'speed',600,'qS',1e6, ...
    'scale',[14;8;14],'I',diag([3e5 9e5 1e6]),'invI',diag(1./[3e5 9e5 1e6]), ...
    'angleGain',[0 0;0 -.5;-3 0;0 -.08;-.5 0;0 .1], ...
    'controlGain',[0 0 0;0 0 .2;-.4 0 0;0 .2 .02;-.8 0 0;0 .01 -.15], ...
    'rudderEvenGain',zeros(6,1),'mach',4);
a=.1; ref=[sin(a);0;-cos(a);0;0;0]*P.mass*P.g/P.qS;
P.C0=ref-P.angleGain*[a;0]; tr=struct('x',[a;zeros(5,1)],'u',zeros(3,1));
assert(max(abs(rtm_rhs(tr.x,tr.u,P)))<1e-12);
design=rtm_lqi(rtm_linearize(P,tr),[1 10 1 10 10 1 1 1],true);
% Native CSV translation must reproduce the same synthetic physical model.
c=[ref([1 3 5])' P.angleGain([1 3 5],1)' P.angleGain([2 4 6],2)' ...
    P.controlGain([1 3 5],1)' P.controlGain([2 4 6],2)' P.controlGain(:,3)'];
names=["CX0","CZ0","Cm0","CX_alpha","CZ_alpha","Cm_alpha","CY_beta","Cl_beta","Cn_beta", ...
    "CX_delta_e","CZ_delta_e","Cm_delta_e","CY_delta_a","Cl_delta_a","Cn_delta_a", ...
    "CX_dr","CY_dr","CZ_dr","Cl_dr","Cm_dr","Cn_dr"];
row=struct;
for j=1:21
    name=names(j); if j>3, name=name+"_per_rad"; end
    row.(name)=c(j);
end
row.sref_m2=1; row.cref_m=8; row.bref_m=14; row.q_pa=1e6; row.velocity_m_s=600;
row.alpha_ref_deg=rad2deg(a); row.moment_ref_X_BASIC_m=8.55;
row.moment_ref_Y_BASIC_m=0; row.moment_ref_Z_BASIC_m=0;
mass=struct('bare_mass_kg',P.mass-4000,'cg_x_m',8.55,'cg_y_m',0,'cg_z_m',0, ...
    'Ixx_kg_m2',3e5,'Iyy_kg_m2',9e5,'Izz_kg_m2',1e6,'Ixy_kg_m2',0,'Ixz_kg_m2',0,'Iyz_kg_m2',0);
d=struct('q',ones(1,5)*1e6,'speed',ones(1,5)*600,'nz',ones(1,5), ...
    'mach',ones(1,5)*4,'alpha',ones(1,5)*a,'x_ns_m',8.55,'referenceLD',ones(1,5));
% Positive drag preserves finite lift/drag while leaving equilibrium unchanged.
drag=.02; row.CX0=row.CX0-drag*cos(a); row.CZ0=row.CZ0-drag*sin(a);
[native,trim,base]=rtmb_native_case(struct2table(row),struct2table(mass),d,3);
assert(abs(base.trim_alpha_deg-rad2deg(a))<1e-10 && norm(trim.u)<1e-10);
assert(norm(native.angleGain-P.angleGain,'fro')<1e-12 && norm(native.controlGain-P.controlGain,'fro')<1e-12);
assert(norm(native.I-P.I,'fro')<1e-8 && native.mass==P.mass && base.rhs_residual<1e-10);
cfg=rtm_profile(struct('dt',.002,'smoke_mode',true),4);
[retuned,selected,audit]=rtm_control_search(native,trim,cfg,design.weights,"JC");
assert(height(audit)==4 && isfinite(retuned.J_Ck) && all(isfinite(selected.K),'all'));
[kernel,backend]=rtm_mex; assert(~isempty(kernel));
assert(startsWith(string(backend.cache_dir),string(tempdir)));
cfg=struct('dt',.002); parity=zeros(2,2);
for j=1:2
    mach=4; if j==2, mach=12; end
    cfg=rtm_profile(cfg,mach); gains=cat(3,design.K,.97*design.K);
    [s,h]=rtm_simulate(P,tr,gains,cfg,"mex");
    [sm,hm]=rtm_simulate(P,tr,gains,cfg,"matlab");
    assert(isequal(isfinite(s),isfinite(sm)) && isequal(isnan(s),isnan(sm)));
    finite=isfinite(s); parity(j,:)=[max(abs(s(finite)-sm(finite))),max(abs(h-hm),[],'all')];
    assert(all(parity(j,:)<1e-10),'RTMB:Parity','15/20 s replay parity failed.');
    assert(size(h,1)==round(cfg.duration/cfg.dt)+1 && all(isfinite(h),'all'));
    assert(all(s(:,12)==1));
    assert(all(rtm_command([0 1 1.5 cfg.profile(4) cfg.profile(5) cfg.duration],cfg.profile)==[0 0 1 1 0 0]));
end
result=struct('status','PASSED','checkcode_files',numel(files),'checkcode_warnings',warnings, ...
    'synthetic_profiles_s',[15 20],'parity_summary_history_max',parity,'backend',backend,'matlab_version',version);
output=fullfile(project,'output','MA37B_RT_Morph_Knee_backsubstitution','results_analysis');
if ~isfolder(output), mkdir(output); end
rtm_json(fullfile(output,'matlab_verification.json'),result); disp(result);
end
