function m = sixdof_build(cfg,project)
%SIXDOF_BUILD Nonlinear rigid aerodynamics plus local, two-way ASE increments.
parent=fullfile(project,cfg.output_dir); source=fullfile(project,cfg.source_dir);
d=load(fullfile(parent,'results_analysis','sixdof_inputs.mat'));
m=d; m.cfg=cfg; m.source=source; m.S=diag([-1,1,-1]); m.S6=blkdiag(m.S,m.S);
m.inertia=m.S*d.inertiaBasicKgM2*m.S; m.g=9.80665;
m.V0=4*sqrt(1.4*287.05287*216.65);
m.R0=sixdof_frame([cos(d.sourceAlphaRad/2);0;sin(d.sourceAlphaRad/2);0]);
m.v0=[m.V0*cos(d.sourceAlphaRad);0;m.V0*sin(d.sourceAlphaRad)];
m.omegaAct=2*pi*cfg.actuator_frequency_hz;
T=blkdiag(d.modalFromMotion,eye(44));
m.Q=zeros(50,50,13); m.Qdelta=zeros(50,13);
for k=1:13
    m.Q(:,:,k)=T'*d.coefficients(:,1:50,k)*T;
    m.Qdelta(:,k)=T'*d.coefficients(:,51,k);
end
% A rigid translation cannot alter static downwash. Remove only the measured
% reconstruction noise in this bridge, while preserving all source matrices.
m.translationNoise=norm(m.Q(:,1:3,1),'fro'); m.Q(:,1:3,1)=0;
m.steadyTranslation=m.Q(:,1:3,2);
for k=1:10
    m.steadyTranslation=m.steadyTranslation+m.Q(:,1:3,3+k)/m.beta(k);
end
m.Mee=d.modalMass(7:50,7:50); m.Kee=d.modalStiffness(7:50,7:50);
m.Cee=d.modalDamping(7:50,7:50);
m.mechanicalMass=blkdiag(m.massKg*eye(3),m.inertia,m.Mee);
assert(all(eig(m.inertia)>0),'SixDOF:Inertia','Inertia tensor must be positive definite.');
raw=readtable(cfg.rigid_aerodynamics_file,Sheet="六分量系数", ...
    TextType="string",VariableNamingRule="preserve");
assert(height(raw)==90 && all(raw.("提取状态")=="完整"), ...
    'SixDOF:Workbook','Expected 90 complete six-component rows.');
numeric=raw{:,{'Ma','动压 (bar)','攻角 (deg)','侧滑 (deg)', ...
    'Sref (m2)','Cref (m)','Bref (m)','X_cg (m)','Y_cg (m)','Z_cg (m)', ...
    'CFx','CFy','CFz','CMx','CMy','CMz'}};
assert(all(isfinite(numeric),'all') && all(raw.("数据类型")=="Totl"), ...
    'SixDOF:Workbook','Missing coefficient or mixed pressure/total data.');
assert(max(abs(numeric(:,5:10)-numeric(1,5:10)),[],'all')<1e-8, ...
    'SixDOF:Reference','References differ across rows.');
m.sref=numeric(1,5); m.cref=numeric(1,6); m.bref=numeric(1,7);
m.aeroCG=numeric(1,8:10)';
assert(norm(m.aeroCG-m.cgBasicM)<1e-5,'SixDOF:Reference','Aerodynamic/structural CG mismatch.');
m.machGrid=unique(numeric(:,1)); m.alphaGrid=deg2rad(unique(numeric(:,3)));
m.betaGrid=deg2rad(unique(numeric(:,4))); m.aero=cell(6,1);
assert(numel(m.machGrid)*numel(m.alphaGrid)*numel(m.betaGrid)==90, ...
    'SixDOF:Workbook','Incomplete Cartesian grid.');
gridSize=[numel(m.machGrid),numel(m.alphaGrid),numel(m.betaGrid)];
[~,im]=ismember(numeric(:,1),m.machGrid); [~,ia]=ismember(deg2rad(numeric(:,3)),m.alphaGrid);
[~,ib]=ismember(deg2rad(numeric(:,4)),m.betaGrid); ix=sub2ind(gridSize,im,ia,ib);
assert(numel(unique(ix))==90,'SixDOF:Workbook','Duplicate aerodynamic condition.');
m.rigidDataCheck=checkNativeCoefficients(raw,numeric,cfg.rigid_aerodynamics_file);
for k=1:6
    values=zeros(gridSize); values(ix)=numeric(:,10+k);
    m.aero{k}=griddedInterpolant({m.machGrid,m.alphaGrid,m.betaGrid},values,'linear','none');
end
assert(max(abs(d.distributedConditions-numeric(:,1:4)),[],'all')<1e-8, ...
    'SixDOF:DistributedData','Distributed-load conditions differ from workbook.');
values=zeros([gridSize,44]);
for k=1:44
    one=zeros(gridSize); one(ix)=d.distributedModalForcePerPa(:,k); values(:,:,:,k)=one;
end
m.modalAero=griddedInterpolant({m.machGrid,m.alphaGrid,m.betaGrid},values,'linear','none');
oldStatic=m.qReferencePa*(m.Q(1:6,7:50,1)*m.staticElasticModal+ ...
    m.Q(1:6,1:6,1)*m.motionFromModal*m.staticRigidModal);
loadScale=[ones(3,1);1/m.bref;1/m.cref;1/m.bref];
m.sourceStaticFeedbackError=norm(loadScale.*(oldStatic-m.sourceElasticWrenchBasic))/ ...
    norm(loadScale.*m.sourceElasticWrenchBasic);
% Reconstruct the published 602-state realization before changing coordinates.
n=50; nr=10; A=zeros(602); B=zeros(602,1); rhs=zeros(50,602);
c=d.coefficients; p=d.qReferencePa; tau=d.tauReferenceS; w=m.omegaAct; z=cfg.actuator_damping_ratio;
effective=d.modalMass-p*tau^2*c(:,1:50,3);
A(1:50,51:100)=eye(n); rhs(:,1:50)=-d.modalStiffness+p*c(:,1:50,1);
rhs(:,51:100)=-d.modalDamping+p*tau*c(:,1:50,2);
rhs(:,601)=p*(c(:,51,1)-tau^2*w^2*c(:,51,3));
rhs(:,602)=p*(tau*c(:,51,2)-2*z*w*tau^2*c(:,51,3));
for k=1:nr
    lag=100+(k-1)*50+(1:50); rhs(:,lag)=p*eye(n);
    A(lag,lag)=-d.beta(k)/tau*eye(n); A(lag,51:100)=c(:,1:50,3+k);
    A(lag,602)=c(:,51,3+k);
end
A(51:100,:)=effective\rhs; B(51:100)=effective\(p*tau^2*w^2*c(:,51,3));
A(601,602)=1; A(602,601:602)=[-w^2,-2*z*w]; B(602)=w^2;
reference=load(fullfile(source,'ase_state_space.mat'));
m.sourceRealizationError=max(norm(A-reference.A,'fro')/norm(reference.A,'fro'), ...
    norm(B-reference.B)/norm(reference.B));
assert(m.sourceRealizationError<1e-11,'SixDOF:Source','Source ASE reconstruction failed.');
% Initial horizontal flight: solve instantaneous lift=weight and My=0.
% No thrust: drag subsequently decelerates the aircraft.
scale=[m.massKg*m.g;m.massKg*m.g*m.cref];
cost=@(u)sum((trimResidual(u,m)./scale).^2);
opts=optimset('Display','off','TolX',1e-11,'TolFun',1e-16,'MaxFunEvals',1200);
[u,~,exitflag]=fminsearch(cost,[m.sourceAlphaRad;m.sourceElevatorRad],opts);
[residual,elastic,wrench]=trimResidual(u,m);
assert(exitflag>0 && norm(residual./scale)<1e-6, ...
    'SixDOF:Trim','No longitudinal initial balance inside the current table.');
assert(u(1)>min(m.alphaGrid) && u(1)<max(m.alphaGrid) && ...
    abs(rad2deg(u(2)))<cfg.elevator_limit_deg,'SixDOF:Trim','Initial trim outside available limits.');
m.initialAlpha=u(1); m.initialElevator=u(2); m.initialElastic=elastic;
m.initialWrenchBasic=wrench; m.trimResidual=residual./scale;
m.initial=zeros(603,1); m.initial(3)=-cfg.initial_altitude_m;
m.initial(4:6)=[m.V0*cos(u(1));0;m.V0*sin(u(1))];
m.initial(7:10)=[cos(u(1)/2);0;sin(u(1)/2);0];
m.initial(14:57)=elastic; m.initial(602)=u(2);
end

function [r,eta,wrench] = trimResidual(u,m)
alpha=u(1); delta=u(2);
if alpha<=min(m.alphaGrid) || alpha>=max(m.alphaGrid) || abs(delta)>deg2rad(30)
    r=[1e12;1e12]; eta=zeros(44,1); wrench=zeros(6,1); return
end
p=m.qReferencePa;
distributed=reshape(m.modalAero(4,alpha,0),44,1);
eta=(m.Kee-p*m.Q(7:50,7:50,1))\ ...
    (p*distributed+p*m.Qdelta(7:50,1)*delta);
wrench=sixdof_rigid_wrench(m,4,alpha,0,p)+p*m.Qdelta(1:6,1)*delta+ ...
    p*m.Q(1:6,7:50,1)*eta;
lift=wrench(3)*cos(alpha)-wrench(1)*sin(alpha);
r=[lift-m.massKg*m.g;wrench(5)];
end

function checks = checkNativeCoefficients(raw,numeric,workbook)
[folder,stem]=fileparts(workbook); root=fullfile(folder,stem);
projects=unique(raw.("结果项目")); maxError=0; windError=0;
for i=1:numel(projects)
    project=projects(i); selected=find(raw.("结果项目")==project);
    for k=1:6
        fields=["CFx","CFy","CFz","CMx","CMy","CMz"];
        native=readDat(fullfile(root,project,project+"."+fields(k)+".Totl.dat"));
        assert(size(native,1)==numel(selected),'SixDOF:NativeData','Native coefficient count mismatch.');
        for row=selected'
            error=max(abs(native(:,1:4)-numeric(row,1:4)),[],2);
            match=find(error<1e-8);
            assert(isscalar(match),'SixDOF:NativeData','Nonunique native condition.');
            maxError=max(maxError,abs(native(match,5)-numeric(row,10+k)));
        end
    end
    % Wind-force files independently fix the alpha/axial-force projection sign.
    lift=readDat(fullfile(root,project,project+".CLw.Totl.dat"));
    drag=readDat(fullfile(root,project,project+".CDw.Totl.dat"));
    for row=selected'
        if abs(numeric(row,4))>1e-8, continue; end
        match=max(abs(lift(:,1:4)-numeric(row,1:4)),[],2)<1e-8;
        matchD=max(abs(drag(:,1:4)-numeric(row,1:4)),[],2)<1e-8;
        assert(nnz(match)==1 && nnz(matchD)==1,'SixDOF:NativeData','Nonunique wind-axis condition.');
        alpha=deg2rad(numeric(row,3));
        predicted=[numeric(row,13)*cos(alpha)-numeric(row,11)*sin(alpha), ...
            numeric(row,11)*cos(alpha)+numeric(row,13)*sin(alpha)];
        windError=max(windError,max(abs(predicted-[lift(match,5),drag(matchD,5)])));
    end
end
assert(maxError<1e-9 && windError<1e-7,'SixDOF:NativeData','Native table or wind transform failed.');
checks=struct('status',"PASS",'coefficientCount',540,'maximumCoefficientDifference',maxError, ...
    'maximumWindTransformDifference',windError,'nativeCompletion',"NOT_VERIFIED_NO_RUN_LOG");
end

function values = readDat(file)
lines=readlines(file); first=find(startsWith(strtrim(lines),"Function Data:"),1);
assert(~isempty(first),'SixDOF:NativeData','Missing Function Data block.');
values=sscanf(strjoin(lines(first+2:end),newline),'%f',[5,Inf])';
assert(size(values,2)==5 && all(isfinite(values),'all'),'SixDOF:NativeData','Malformed native DAT.');
end
