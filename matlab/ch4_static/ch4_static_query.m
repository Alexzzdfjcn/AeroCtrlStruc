function [P, trim, base, sinfo] = ch4_static_query(ch3Model, surr, x_m, x_s, x_ns, k, elasticScale, pre)
%CH4_STATIC_QUERY RT three-input frozen plant, coupled trim and static gates.
% x_m=[SF deg,TW deg,HL mm], x_s=[wi,wo,tail,wr] thickness multipliers.
% elasticScale defaults to 1; 0 with baseline sizing inherits Ch3 mass exactly.
% pre optionally supplies Y3/cov3/cy3 and Yel/mInfo to reuse batch predictions.
% Native replay supplies nativeD (6x5, at native total CG) and nativeMass.
% nativeEtaDr overrides raw dr increments with an intrinsic effectiveness ratio;
% optional nativeEtaDrRoll overrides the effective roll ratio (zero scale gives 1).
% Otherwise surrogate v(39), clamped to [0,1.5], scales the shielded rigid dr.
% Optional pre.thermal_rE_target and pre.thermal_sigma_allow_mpa override the
% elastic modulus ratio (uniform compliance + divergence scaling) and allowable
% stress at Mach k; optional pre.hull61 or pre.in61/sd61 supply 61-config hull.
if nargin<7 || isempty(elasticScale), elasticScale=1; end
if nargin<8 || isempty(pre), pre=struct; end
validateLayout(surr);
assert(isscalar(k) && ismember(k,1:5));
d=ch3Model.data;
if isfield(pre,'Y3')
    Y3=pre.Y3; coverage=pre.cov3; cy=pre.cy3;
else
    [Y3,coverage,cy]=rtm_predict(ch3Model,x_m,"smooth");
end
if isfield(pre,'Yel')
    Yel=pre.Yel; mInfo=pre.mInfo;
else
    [Yel,mInfo]=ch4_eval_surrogate(surr,x_m,x_s,x_ns);
end
[in61,sd61]=resolveHull61(surr,ch3Model,x_m,pre);
% Group TPS and Ch3 log-Cholesky UK differ; inherit Ch3's exact rigid limit.
rigidLimit=elasticScale==0 && all(x_s==1) && ~isfield(pre,'nativeMass');
if rigidLimit
    [mass,cg,iv]=rtm_mass(Y3,x_ns,cy);
    mInfo.bare_mass_kg=Y3(1); mInfo.total_mass_kg=mass;
    mInfo.cg_bare_basic=[Y3(2);cy;Y3(3)]; mInfo.cg_total_basic=cg(:);
    mInfo.I_total_frd=[iv(1) iv(4) iv(5);iv(4) iv(2) iv(6);iv(5) iv(6) iv(3)];
elseif isfield(pre,'nativeMass')
    mInfo=pre.nativeMass;
end
[A,even]=rtm_aero(Y3(12+(k-1)*21+(1:21)),Y3,mInfo.cg_total_basic(:)'-[Y3(2),cy,Y3(3)]);
A=reshape(A,6,6); even=even(:); A_rig=A;
v=Yel(1,(k-1)*45+(1:45)); b_half=Yel(1,226);
gammaE=1.0;
if isfield(pre,'thermal_rE_target') && ~isempty(pre.thermal_rE_target)
    rENom=1.0;
    if isfield(surr,'e_ratios') && numel(surr.e_ratios)>=k
        rENom=double(surr.e_ratios(k));
    end
    gammaE=double(pre.thermal_rE_target)/max(rENom,1e-12);
end
lam0=max(0,v(36));
if elasticScale>0 && abs(gammaE-1.0)>1e-12
    if lam0>=0.99*gammaE
        effScale=elasticScale*100.0/max(gammaE,1e-12);
    else
        effScale=elasticScale*(1.0-lam0)/(gammaE-lam0);
    end
    qOverQdiv=max(0,elasticScale*lam0/gammaE);
else
    effScale=elasticScale;
    qOverQdiv=max(0,elasticScale*lam0);
end
sigAllow=double(surr.sigma_allow_mpa(k));
if isfield(pre,'thermal_sigma_allow_mpa') && ~isempty(pre.thermal_sigma_allow_mpa)
    sigAllow=double(pre.thermal_sigma_allow_mpa);
end
D=effScale*[v(1:6)' v(7:12)' v(13:18)' v(19:24)' [0;v(25);0;v(26);0;v(27)]];
scale=[Y3(6);Y3(5);Y3(6)];
if isfield(pre,'nativeD')
    D=pre.nativeD;
else
    cg_doe=(mInfo.bare_mass_kg*mInfo.cg_bare_basic(:)+4000*[double(surr.x_ns_doe_ref_m);0;0])/mInfo.total_mass_kg;
    arm_el=diag([-1 1 -1])*(cg_doe-mInfo.cg_total_basic(:));
    D(4:6,1:4)=(scale.*D(4:6,1:4)+cross(repmat(arm_el,1,4),D(1:3,1:4),1))./scale;
end
% Local V-tail elasticity scales the shielded rigid authority at the current CG.
if isfield(pre,'nativeEtaDr') || ~isfield(pre,'nativeD')
    etaDr=max(0,min(1.5,v(39)));
    if isfield(pre,'nativeEtaDr'), etaDr=double(pre.nativeEtaDr); end
    etaDrEff=1+effScale*(etaDr-1); etaRollEff=etaDrEff;
    if isfield(pre,'nativeEtaDr') && isfield(pre,'nativeEtaDrRoll')
        etaRollEff=double(pre.nativeEtaDrRoll);
    end
    if elasticScale==0, etaRollEff=1; end
    D(:,5)=[0;(etaDrEff-1)*A_rig(2,6);0;(etaRollEff-1)*A_rig(4,6);0;(etaDrEff-1)*A_rig(6,6)];
elseif elasticScale==0
    D(:,5)=0;
end
% Symmetric aircraft: zero mesh-discretization lon/lat cross-coupling.
D([2 4 6],[1 3])=0;
D([1 3 5],[2 4 5])=0;
A(:,1)=A(:,1)+D(:,1)*d.alpha(k); A(:,2:6)=A(:,2:6)+D;
I=mInfo.I_total_frd;
P=struct('mass',mInfo.total_mass_kg,'g',9.80665,'nz',d.nz(k),'speed',d.speed(k), ...
    'qS',d.q(k)*Y3(4),'scale',scale,'I',I,'invI',I\eye(3), ...
    'C0',A(:,1)-A(:,2)*d.alpha(k),'angleGain',A(:,2:3),'controlGain',A(:,4:6), ...
    'rudderEvenGain',even,'mach',d.machs(k),'cgBasic',mInfo.cg_total_basic(:)','x_ns_m',x_ns);
trim=struct('x',nan(6,1),'u',nan(3,1),'rhs_residual',inf,'status',"FAILED");
try
    if rigidLimit
        s=rtm_evaluate(Y3,x_ns,d,d.referenceLD,cy);
        [~,tr]=rtm_case(Y3,x_ns,cy,d,k,s); trim=tr; trim.status="CONVERGED";
    else
        [a,u]=solveTrim(A,even,d.alpha(k),P.nz*P.mass*P.g/P.qS);
        [~,c]=rtm_rhs([a;zeros(5,1)],u,P);
        phi=asin(max(-1,min(1,-P.qS*c(2)/(P.mass*P.nz*P.g*cos(a)))));
        tr=struct('x',[a;0;0;0;0;phi],'u',u);
        residual=max(abs(rtm_rhs(tr.x,u,P)));
        if all(isfinite([tr.x;u])) && isfinite(residual) && residual<1e-8
            trim=tr; trim.rhs_residual=residual; trim.status="CONVERGED";
        end
    end
catch
    trim.status="FAILED";
end
a=trim.x(1); u=trim.u;
[~,C]=rtm_rhs(trim.x,u,P);
CL=C(1)*sin(a)-C(3)*cos(a); CD=-C(1)*cos(a)-C(3)*sin(a);
cla=A(1,2)*sin(a)+C(1)*cos(a)-A(3,2)*cos(a)+C(3)*sin(a);
SM=-A(5,2)/cla;
dyn=A(6,3)*cos(a)-I(3,3)/I(1,1)*A(4,3)*sin(a);
lcdp=A(6,3)-A(4,3)*A(6,5)/A(4,5);
drGain=A(:,6)+even*(2*u(3)/deg2rad(15));
detLN=A(4,5)*drGain(6)-drGain(4)*A(6,5);
LD=CL/CD; ratio=LD/d.referenceLD(k); smMin=[-.15 .02 .02 .02 0];
valid=trim.status=="CONVERGED" && all(isfinite([LD SM dyn lcdp detLN])) && CL>0 && CD>0 && all(eig(I)>0);
ok=valid && abs(rad2deg(u(1)))<=20 && SM>=smMin(k) && ratio>=.95 && dyn>1e-10 && detLN>1e-10;
if k<=2, ok=ok && lcdp>1e-10; end
violation=max(0,abs(rad2deg(u(1)))/20-1)+max(0,(smMin(k)-SM)/.1) ...
    +max(0,.95-ratio)+max(0,(1e-10-dyn)/.1)+max(0,(1e-10-detLN)/.001);
if k<=2, violation=violation+max(0,(1e-10-lcdp)/.1); end
if ~valid, violation=1e6; end
base=struct('Mach',d.machs(k),'LD',LD,'LD_ratio',ratio,'SM',SM,'Cn_beta_dynamic',dyn, ...
    'Cn_beta_dyn',dyn,'LCDP',lcdp,'detLN',detLN,'trim_alpha_deg',rad2deg(a), ...
    'trim_elevator_deg',rad2deg(u(1)),'trim_aileron_deg',rad2deg(u(2)), ...
    'trim_rudder_deg',rad2deg(u(3)),'static_feasible',logical(ok),'violation',violation);
rigC=A_rig(:,1)+A_rig(:,2)*(a-d.alpha(k))+A_rig(:,4:6)*u+even*(u(3)^2/deg2rad(15));
rigCla=A_rig(1,2)*sin(a)+rigC(1)*cos(a)-A_rig(3,2)*cos(a)+rigC(3)*sin(a);
deltaSM=SM-(-A_rig(5,2)/rigCla);
sinfo=struct('coverage',coverage,'mass',mInfo,'elastic_scale',elasticScale, ...
    'effective_elastic_scale',effScale,'thermal_gamma_E',gammaE, ...
    'inside_61_hull',logical(in61(1)),'inside_ch3_hull',logical(coverage.inside_training_hull(1)), ...
    'hull_signed_dist',double(sd61(1)), ...
    'eta_de',1+D(5,3)/A_rig(5,4),'eta_da',1+D(4,4)/A_rig(4,5), ...
    'eta_dr',1+D(6,5)/A_rig(6,6),'eta_dr_roll',1+D(4,5)/A_rig(4,6), ...
    'delta_SM_el',deltaSM,'delta_x_np_el_m',deltaSM*Y3(5), ...
    'w_tip_per_alpha',effScale*v(28),'w_tip_per_de',effScale*v(29), ...
    'twist_per_alpha',effScale*v(30),'twist_per_de',effScale*v(31), ...
    'b_half_ref_m',b_half,'sigma_2p5g_mpa',max(0,v(32:35)), ...
    'sigma_allow_mpa',sigAllow,'q_over_qdiv',qOverQdiv, ...
    'dC_a',D(:,1),'dC_b',D(:,2),'dC_de',D(:,3),'dC_da',D(:,4),'dC_dr',D(:,5));
end

function [in61,sd61]=resolveHull61(surr,ch3Model,x_m,pre)
persistent hullCache keyCache
if isfield(pre,'in61') && isfield(pre,'sd61')
    in61=logical(pre.in61); sd61=double(pre.sd61); return;
end
if isfield(pre,'hull61') && ~isempty(pre.hull61)
    [in61,sd61]=ch4_check_hull(pre.hull61,x_m); return;
end
if isfield(surr,'Um61') && ~isempty(surr.Um61)
    key=double(surr.Um61);
else
    key=double(ch3Model.data.u(1:min(61,size(ch3Model.data.u,1)),:));
end
if isempty(hullCache) || ~isequal(key,keyCache)
    hullCache=ch4_build_hull(surr,ch3Model,"surr_61");
    keyCache=key;
end
[in61,sd61]=ch4_check_hull(hullCache,x_m);
end

function [a,u]=solveTrim(A,even,a0,target)
% Exact Ch3 bracketed root selection followed by four coupled Newton steps.
det=A(4,5)*A(6,6)-A(4,6)*A(6,5);
cols=[1 2 4];
da=(-A(4,cols)*A(6,6)+A(4,6)*A(6,cols))/det;
dr=(-A(4,5)*A(6,cols)+A(4,cols)*A(6,5))/det;
E=A([1 3 5],cols)+A([1 3 5],5)*da+A([1 3 5],6)*dr;
de0=-(E(3,1)-E(3,2)*a0)/E(3,3); dea=-E(3,2)/E(3,3);
bx=E(1,1)-E(1,2)*a0+E(1,3)*de0; ax=E(1,2)+E(1,3)*dea;
bz=E(2,1)-E(2,2)*a0+E(2,3)*de0; az=E(2,2)+E(2,3)*dea;
grid=deg2rad(-30:.25:70);
f=(bx+ax*grid).*sin(grid)-(bz+az*grid).*cos(grid)-target;
ci=find(f(1:end-1).*f(2:end)<=0); assert(~isempty(ci),'Ch4:Trim','No lift root.');
lo=grid(ci); hi=grid(ci+1); flo=f(ci);
for iteration=1:48
    mid=(lo+hi)/2; fm=(bx+ax*mid).*sin(mid)-(bz+az*mid).*cos(mid)-target;
    same=flo.*fm>0; lo(same)=mid(same); flo(same)=fm(same); hi(~same)=mid(~same);
end
roots=(lo+hi)/2; [~,idx]=min(abs(roots-a0)); a=roots(idx); de=de0+dea*a;
u=[de;da*[1;a-a0;de];dr*[1;a-a0;de]];
for iteration=1:4
    C=A(:,1)+A(:,2)*(a-a0)+A(:,4:6)*u+even*(u(3)^2/deg2rad(15));
    residual=[C(1)*sin(a)-C(3)*cos(a)-target;C(4:6)];
    gain=A(:,[2 4 5 6]); gain(:,4)=gain(:,4)+even*(2*u(3)/deg2rad(15));
    jac=[gain(1,:)*sin(a)-gain(3,:)*cos(a);gain(4:6,:)];
    jac(1,1)=jac(1,1)+C(1)*cos(a)+C(3)*sin(a);
    assert(all(isfinite(jac),'all') && rcond(jac)>eps,'Ch4:Trim','Singular trim Jacobian.');
    step=jac\residual; a=a-step(1); u=u-step(2:4);
end
end

function validateLayout(surr)
persistent checked
labels=string(surr.target_labels(:));
if isequal(labels,checked), return; end
coef=["CX","CY","CZ","Cl","Cm","Cn"]; suffix=strings(0,1);
for term=["alpha","beta","de","da"]
    suffix=[suffix;"d"+coef(:)+"_"+term]; %#ok<AGROW>
end
suffix=[suffix;"dCY_dr";"dCl_dr";"dCn_dr";"w_tip_per_alpha";"w_tip_per_de"; ...
    "twist_per_alpha";"twist_per_de";"sigma_wi_mpa";"sigma_wo_mpa"; ...
    "sigma_tail_mpa";"sigma_wr_mpa";"q_over_qdiv";"eta_de";"eta_da";"eta_dr"; ...
    "delta_SM_el";"q_div_ratio";"w_tip_m";"twist_tip_deg";"sigma_max_mpa";"sigma_ratio"];
expected=strings(226,1); prefixes=["Ma0p6","Ma1p4","Ma4p0","Ma8p0","Ma12p0"];
for k=1:5, expected((k-1)*45+(1:45))=prefixes(k)+"_"+suffix; end
expected(226)="b_half_ref_m";
assert(isequal(labels,expected),'Ch4:TargetLayout','Expected exact RT 5x45+1 target layout.');
checked=labels;
end
