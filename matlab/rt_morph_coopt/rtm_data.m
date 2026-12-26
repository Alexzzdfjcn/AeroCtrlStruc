function d = rtm_data(o)
%RTM_DATA Read-only native coefficients, manifest and frozen shared hardware.
read=@(p)readtable(p,Encoding='UTF-8',TextType='string',VariableNamingRule='preserve');
low=sortrows(read(o.low_csv),{'mach','shape_id'}); mass=sortrows(read(o.mass_csv),'shape_id');
high=sortrows(read(o.high_csv),{'mach','geometry_id'}); b=jsondecode(fileread(o.baseline));
manifest=jsondecode(fileread(o.manifest)); cases=manifest.cases;
assert(height(mass)>=16 && height(low)==5*height(mass));
nSamples=height(mass);
assert(isequal(mass.shape_id,(0:nSamples-1)') && all(mass.bare_mass_kg==31665.30723232659));
assert(isequal(b.x_s0_mm(:)',[7 7 7 5]) && isequal(b.x_w_R_star.basic_xyz_m(:)',[8.55 0 0]));
assert(b.x_w_R_star.nonstructural_mass_kg==4000);
xg=[b.x_g_star_mm.Lhead b.x_g_star_mm.Hbody b.x_g_star_mm.Wbody];
assert(max(abs(mass{:,{'Lhead','Hbody','Wbody'}}-xg),[],'all')<1e-9);
names=["CX0","CZ0","Cm0","CX_alpha","CZ_alpha","Cm_alpha", ...
    "CY_beta","Cl_beta","Cn_beta","CX_delta_e","CZ_delta_e","Cm_delta_e", ...
    "CY_delta_a","Cl_delta_a","Cn_delta_a","CX_dr","CY_dr","CZ_dr","Cl_dr","Cm_dr","Cn_dr"];
coordinates=["m_wing_SF_deg","m_wing_TW_deg","m_wing_HL"];
x=mass{:,coordinates}; lower=[-40 -15 0]; upper=[40 15 2500];
assert(isequal(x(1,:),[0 0 0]) && all(x>=lower & x<=upper,'all'));
machs=[.6 1.4 4 8 12]; alpha=zeros(1,5); q=alpha; speed=alpha;
lo=zeros(nSamples,105); hi=nan(nSamples,105); refs=zeros(nSamples,3);
h0=high(high.mach==machs(1),:);
fit=sort(h0.geometry_id(h0.sample_use=="拟合"))';
val=sort(h0.geometry_id(h0.sample_use=="独立验证"))';
assert(~isempty(fit) && isequal(val,[3 31 36 60]) && isempty(intersect(fit,val)));
nHighPerMach=numel(fit)+numel(val);
assert(height(high)==5*nHighPerMach);
assert(numel(cases)==5*6*sum(h0.geometry_id~=0));
states=["REF","ALPHA_p5","BETA_p5","DE_p15","DA_p10","DR_p15"]; statuses=table();
for k=1:5
    l=low(low.mach==machs(k),:); h=high(high.mach==machs(k),:);
    assert(height(l)==nSamples && isequal(l.shape_id,(0:nSamples-1)') && isequal(l{:,coordinates},x));
    assert(height(h)==nHighPerMach);
    assert(isequal(sort(h.geometry_id(h.sample_use=="拟合")),sort(fit(:))));
    assert(isequal(sort(h.geometry_id(h.sample_use=="独立验证")),sort(val(:))));
    complete=strcmpi(string(h.complete_six_states),"true");
    if o.allow_limit_cases
        adoptedException=machs(k)==4 & ismember(h.geometry_id,[40 60]);
        assert(all(complete | adoptedException));
    else
        assert(all(complete),'RTM:IncompleteStates','All six Fluent states must converge.');
    end
    for state=states
        flags=h.(state+"_status"); assert(all(ismember(flags,["MONITOR_CONVERGED","ITERATION_LIMIT_SAVED"])));
        statuses=[statuses;table(h.geometry_id,h.sample_use,repmat(machs(k),height(h),1), ...
            repmat(state,height(h),1),flags,string(h.complete_six_states),string(h.strict_same_fmg_init), ...
            h.no_fmg_states,VariableNames=["geometry_id","sample_use","Mach","state","status", ...
            "source_complete_six_states","source_strict_same_fmg_init","source_no_fmg_states"])]; %#ok<AGROW>
    end
    if k==1, refs=l{:,{'sref','cref','bref'}}; end
    assert(isequal(refs,l{:,{'sref','cref','bref'}}));
    assert(all(abs(h.mass_kg-35665.30723232659)<1e-8));
    assert(max(abs(h{:,coordinates}-x(h.geometry_id+1,:)),[],'all')<1e-9);
    alpha(k)=deg2rad(l.alpha_ref_deg(1)); values=l{:,names};
    values(:,1:3)=values(:,1:3)+values(:,4:6).*(alpha(k)-deg2rad(l.alpha_ref_deg));
    lo(:,(k-1)*21+(1:21))=values;
    values=zeros(height(h),21);
    for j=1:21
        field=names(j); if ~endsWith(field,"0"), field=field+"_per_rad"; end
        values(:,j)=h.(field);
    end
    values(:,1:3)=values(:,1:3)+values(:,4:6).*(alpha(k)-deg2rad(h.alpha_ref_deg));
    hi(h.geometry_id+1,(k-1)*21+(1:21))=values;
    c=cases(find([cases.mach]==machs(k),1));
    q(k)=c.q_pa; speed(k)=c.velocity_m_s;
    assert(abs(.5*c.density_kg_m3*speed(k)^2/q(k)-1)<1e-12);
    for j=1:height(h)
        group=cases([cases.mach]==machs(k) & [cases.geometry_id]==h.geometry_id(j));
        if h.geometry_id(j)==0
            assert(isempty(group)); continue;
        end
        assert(numel(group)==6 && isequal(sort(string({group.state})),sort(states)));
        local=l(l.shape_id==h.geometry_id(j),:);
        assert(abs(local.alpha_ref_deg-h.alpha_ref_deg(j))<1e-10);
        for c=group(:)'
            assert(max(abs([c.sref_m2 c.cref_m c.bref_m]-refs(h.geometry_id(j)+1,:)))<1e-9);
            assert(max(abs(c.moment_origin_basic_m(:)'-local{1,{'cg_x_m','cg_y_m','cg_z_m'}}))<1e-9);
        end
    end
end
nLimit=sum(statuses.status=="ITERATION_LIMIT_SAVED");
nConv=sum(statuses.status=="MONITOR_CONVERGED");
assert(nConv+nLimit==height(statuses));
if ~o.allow_limit_cases
    assert(nLimit==0,'RTM:LimitCases','Expected 0 ITERATION_LIMIT_SAVED cases, got %d.',nLimit);
end
% Raw inertia products become the FRD tensor exactly as in the RT baseline.
raw=mass{:,{'Ixx_kg_m2','Iyy_kg_m2','Izz_kg_m2','Ixy_kg_m2','Ixz_kg_m2','Iyz_kg_m2'}}; raw(:,5)=-raw(:,5);
encoded=zeros(nSamples,6);
for j=1:nSamples
    I=raw(j,:); L=chol([I(1) I(4) I(5);I(4) I(2) I(6);I(5) I(6) I(3)],'lower');
    encoded(j,:)=[log(diag(L))' L(2,1) L(3,1) L(3,2)];
end
d=struct('options',o,'baseline',b,'ids',(0:nSamples-1)','n_samples',nSamples,'x',x,'u',2*(x-lower)./(upper-lower)-1, ...
    'lower',lower,'upper',upper,'fit_ids',fit,'val_ids',val,'machs',machs,'mach',machs, ...
    'names',names,'low',lo,'high',hi,'mass_table',mass,'low_table',low,'high_table',high, ...
    'geometry',[mass{:,{'cg_x_m','cg_y_m','cg_z_m'}} encoded refs], ...
    'raw_inertia',raw,'alpha',alpha,'q',q,'speed',speed,'nz',[1 1 1 .89 .75], ...
    'referenceLD',b.reference_ld(:)','statuses',statuses,'bare_mass_kg',31665.30723232659, ...
    'total_mass_kg',35665.30723232659,'x_ns_m',8.55);
end
