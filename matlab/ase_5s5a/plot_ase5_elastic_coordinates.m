function summary = plot_ase5_elastic_coordinates()
%PLOT_ASE5_ELASTIC_COORDINATES Export actual closed-loop 5S+5A responses.
% Uses the verified nominal snapshot; does not rebuild or save the models.
folder=fileparts(mfilename('fullpath'));project=fileparts(fileparts(folder));
addpath(folder,fullfile(project,'matlab','rigid6dof'));
analysis=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE','results_analysis');
v=load(fullfile(analysis,'closed_loop_verification.mat'),'summary','P','L','E','S');
assert(strcmp(v.summary.status,'CLOSED_LOOP_LOCAL_VERIFIED'),'ASE5:Verification','Use the verified closed-loop baseline.');
P=v.P;L=v.L;E=v.E;S=v.S;mdl='MAX37B_Locked0_ASE_Ma4';
labels=["S"+(1:5),"A"+(1:5)];nativeIDs=S.native_mode_ids(:)';
matlabPath=addpath(fileparts(folder));
pathCleanup=onCleanup(@()path(matlabPath));
cleanup=aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep the cache alive for this call.
stepTime=1;stopTime=10;amplitude=deg2rad(.05);caseNames=["elevator","aileron"];
summary=struct('status',"ELASTIC_COORDINATE_RESPONSES_COMPLETE",...
    'model',mdl,'baselineSource',"closed_loop_verification.mat",...
    'controller',"VERIFIED_COMPENSATED_LQR",'timeWindowSec',[0 stopTime],...
    'stepTimeSec',stepTime,'stepAmplitudeDeg',rad2deg(amplitude),...
    'injectionPoint',"AFTER_FEEDBACK_FILTER_BEFORE_ACTUATORS",...
    'coordinateOrder',labels,'nativeModeIDs',nativeIDs,'sourceFrequencyHz',S.frequencyHz(:)',...
    'coordinateConvention',"MASS_NORMALIZED; DELTA_ETA = ETA - ETA_TRIM",...
    'etaTrim',E.etaTrim(:)','mach',P.mach0,'altitudeM',P.altitude0,...
    'qbarPa',S.qbar,'massKg',P.mass,'cases',struct([]));
for j=1:2
    fprintf('Running %s +0.05 deg command step, 0-10 s...\n',caseNames(j));
    inputTime=[0;stepTime;stopTime];inputCommand=zeros(3,3);inputCommand(2:3,j)=amplitude;
    ts=timeseries(inputCommand,inputTime);ts=setinterpmethod(ts,'zoh');
    ds=Simulink.SimulationData.Dataset;ds=ds.addElement(ts,'CommandPerturbation3');
    in=Simulink.SimulationInput(mdl);
    in=in.setVariable('P',P,'Workspace',mdl);in=in.setVariable('L',L,'Workspace',mdl);
    in=in.setVariable('E',E,'Workspace',mdl);
    in=in.setVariable('A5',E.actuator,'Workspace','MAX37B_ASE_Actuator');
    in=in.setVariable('A5rateLimit',E.actuator.rateLimit,'Workspace','MAX37B_ASE_Actuator');
    in=in.setVariable('A5positionLimit',E.actuator.positionLimit,'Workspace','MAX37B_ASE_Actuator');
    in=in.setExternalInput(ds);in=in.setPreSimFcn(@setStepInterpolation);
    in=in.setModelParameter('StopTime',num2str(stopTime));
    out=sim(in);
    t=out.yout{8}.Values.Time;motion=out.yout{8}.Values.Data;
    assert(size(motion,2)==30&&t(end)==stopTime,'ASE5:ElasticOutput','Expected 30 elastic outputs over the full window.');
    % ElasticMotion30 = [Delta_eta(10), eta_dot(10), eta_ddot(10)].
    deltaEta=motion(:,1:10);eta=deltaEta+E.etaTrim(:)';
    etaDot=motion(:,11:20);etaDDot=motion(:,21:30);
    [uniqueTime,index]=unique(t,'last');
    t=uniqueTime;deltaEta=deltaEta(index,:);eta=eta(index,:);
    etaDot=etaDot(index,:);etaDDot=etaDDot(index,:);
    actuator=sampleOutput(out,9,t);air=sampleOutput(out,2,t);state=sampleOutput(out,1,t);
    command=interp1(inputTime,inputCommand,t,'previous');
    preStepPeak=max(abs(deltaEta(t<stepTime,:)),[],'all');
    finite=all(isfinite([deltaEta eta etaDot etaDDot actuator air state]),'all');
    domain=all(air(:,1)>=P.alphaLocalBounds(1)&air(:,1)<=P.alphaLocalBounds(2))...
        &&all(abs(air(:,2))<=max(abs(P.betaSampleBounds)))...
        &&all(actuator(:,1)>=P.elevatorBounds(1)&actuator(:,1)<=P.elevatorBounds(2))...
        &&all(abs(actuator(:,2))<=max(abs(P.aileronSampleBounds)));
    positionPeak=max(abs(actuator(:,1:2)),[],1);ratePeak=max(abs(actuator(:,3:4)),[],1);
    limits=all(positionPeak<E.actuator.positionLimit)&&all(ratePeak<E.actuator.rateLimit);
    assert(finite&&domain&&limits&&preStepPeak<1e-7,'ASE5:ResponseChecks',...
        'Response checks: finite=%d, sample domain=%d, actuator limits=%d, pre-step peak=%.6g.',...
        finite,domain,limits,preStepPeak);
    assert(max(abs(deltaEta),[],'all')>1e-8,'ASE5:Excitation','No elastic response was excited.');
    prefix="elastic_coordinates_"+caseNames(j)+"_step";
    metadata=rmfield(summary,'cases');metadata.case=caseNames(j);metadata.commandChannel=j;
    metadata.stepInterpolation="ZERO_ORDER_HOLD";
    metadata.lateralDomainConvention="EXISTING_SYMMETRY_ASSUMPTION_ABSOLUTE_BETA_AND_AILERON_BOUNDS";
    metadata.dataColumns="Time, command3, deltaEta10, eta10, etaDot10, etaDDot10, actuator6, air5";
    save(fullfile(analysis,prefix+".mat"),'t','deltaEta','eta','etaDot','etaDDot',...
        'command','inputTime','inputCommand','actuator','air','metadata');
    names=["time_s","command_elevator_rad","command_aileron_rad","command_thrust_N",...
        "delta_eta_"+labels,"eta_"+labels,"eta_dot_"+labels,"eta_ddot_"+labels,...
        "actual_elevator_rad","actual_aileron_rad","elevator_rate_rad_s","aileron_rate_rad_s",...
        "elevator_acceleration_rad_s2","aileron_acceleration_rad_s2",...
        "alpha_rad","beta_rad","speed_m_s","mach","qbar_Pa"];
    writeCSV(fullfile(analysis,prefix+".csv"),names,[t command deltaEta eta etaDot etaDDot actuator air]);
    fig=coordinateFigure(t,deltaEta,1:10,labels,nativeIDs,S.frequencyHz,caseNames(j),stepTime,S.qbar);
    exportgraphics(fig,fullfile(analysis,prefix+".png"),'Resolution',200);
    savefig(fig,fullfile(analysis,prefix+".fig"));close(fig);
    if j==1
        fig=coordinateFigure(t,deltaEta,1:3,labels,nativeIDs,S.frequencyHz,caseNames(j),stepTime,S.qbar);
        exportgraphics(fig,fullfile(analysis,'elastic_coordinates_elevator_first3.png'),'Resolution',200);
        savefig(fig,fullfile(analysis,'elastic_coordinates_elevator_first3.fig'));close(fig);
    end
    summary.cases(j).case=caseNames(j);summary.cases(j).status="FINITE_IN_DOMAIN_WITHOUT_ACTUATOR_LIMITS";
    summary.cases(j).dataFile=prefix+".mat";summary.cases(j).plotFile=prefix+".png";
    summary.cases(j).sampleCount=numel(t);summary.cases(j).preStepPeakAbsDeltaEta=preStepPeak;
    summary.cases(j).peakAbsDeltaEta=max(abs(deltaEta),[],1);
    summary.cases(j).actualControlPeakDeg=rad2deg(positionPeak);
    summary.cases(j).controlRatePeakDegPerSec=rad2deg(ratePeak);
    summary.cases(j).alphaRangeDeg=rad2deg([min(air(:,1)) max(air(:,1))]);
    summary.cases(j).betaRangeDeg=rad2deg([min(air(:,2)) max(air(:,2))]);
    summary.cases(j).maximumRelativeQbarChange=max(abs(air(:,5)/S.qbar-1));
    fprintf('%s: %d samples; peak |Delta eta| %.6g; domain/limits PASS.\n',...
        caseNames(j),numel(t),max(abs(deltaEta),[],'all'));
end
writeJSON(fullfile(analysis,'elastic_coordinates_summary.json'),summary);
statusFile=fullfile(analysis,'analysis_summary.json');status=jsondecode(fileread(statusFile));
status.elastic_coordinate_response=summary;writeJSON(statusFile,status);
end

function values=sampleOutput(out,port,t)
[time,index]=unique(out.yout{port}.Values.Time,'last');
values=out.yout{port}.Values.Data;values=interp1(time,values(index,:),t);
end

function in=setStepInterpolation(in)
% The model is loaded before PreSimFcn; override this input only for the run.
inputBlock=Simulink.ID.getFullName('MAX37B_Locked0_ASE_Ma4:86');
in=in.setBlockParameter(inputBlock,'Interpolate','off');
end

function fig=coordinateFigure(t,deltaEta,indices,labels,nativeIDs,frequency,caseName,stepTime,qbar)
allModes=numel(indices)==10;
if allModes
    fig=figure('Visible','off','Color','w','Position',[100 100 1200 1320]);
    tl=tiledlayout(fig,5,2,'TileSpacing','compact','Padding','compact');
    order=reshape([1:5;6:10],1,[]);
else
    fig=figure('Visible','off','Color','w','Position',[100 100 1000 780]);
    tl=tiledlayout(fig,3,1,'TileSpacing','compact','Padding','compact');order=indices;
end
for k=order
    ax=nexttile(tl);plot(ax,t,deltaEta(:,k),'Color',[.12 .32 .65],'LineWidth',.8);
    xline(ax,stepTime,'--','Color',[.55 .55 .55]);grid(ax,'on');xlim(ax,[t(1) t(end)]);
    ylabel(ax,"\Delta\eta_{"+labels(k)+"}",'Interpreter','tex');
    title(ax,sprintf('%s | native mode %d | %.3f Hz',labels(k),nativeIDs(k),frequency(k)));
    ax.FontSize=10;ax.YAxis.ExponentMode='auto';
end
xlabel(tl,'Time (s)');ylabel(tl,'Generalized coordinate increment (MASS normalized)');
title(tl,sprintf('Ma4 compensated closed loop | %s command +0.05 deg at 1 s',caseName));
subtitle(tl,sprintf('q = %.3f kPa | Delta eta = eta - eta trim | actuator command disturbance',qbar/1000));
end

function writeJSON(path,value)
fid=fopen(path,'w','n','UTF-8');cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,'PrettyPrint',true));
end

function writeCSV(path,names,values)
% Keep event-adjacent time stamps distinct in the exported double precision.
fid=fopen(path,'w','n','UTF-8');cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',strjoin(names,','));
format=[repmat('%.17g,',1,size(values,2)-1),'%.17g\n'];
fprintf(fid,format,values');
end
