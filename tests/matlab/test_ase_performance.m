function tests = test_ase_performance
tests = functiontests(localfunctions);
end

function m = toy(A,B,C,D,kinds)
m = struct('A',A,'B',B,'C',C,'D',D,'velocity',1,'basisID',"analytic_fixture", ...
    'trackingIndices',1:size(A,1),'referencePoles',eig(A), ...
    'referenceKinds',repmat(string(kinds),size(A,1),1),'unmatchedAreAuxiliary',true);
end

function testScalarGramianHSVResidue(t)
m = toy(-2,3,4,0,"ELASTIC"); r = ase_spectrum(m);
verifyEqual(t,r.poles.ResidueFro,12,'AbsTol',1e-12);
verifyEqual(t,r.gramianSingularValues.ControllabilitySV,9/4,'AbsTol',1e-12);
verifyEqual(t,r.gramianSingularValues.ObservabilitySV,4,'AbsTol',1e-12);
verifyEqual(t,r.gramianSingularValues.HankelSV,3,'AbsTol',1e-12);
verifyTrue(t,isnan(r.poles.Zeta)); verifyEqual(t,r.absoluteDampingMargin,2);
end

function testOscillatoryDamping(t)
m = toy([-.2 -2;2 -.2],[1;0],[1 0],0,"ELASTIC"); r = ase_spectrum(m);
verifyEqual(t,r.zetaMinElastic,.2/sqrt(4.04),'AbsTol',1e-12);
verifyEqual(t,r.poles.FrequencyHz,[1;1]/pi,'AbsTol',1e-12);
end

function testResidueSimilarityInvariantButModalNormsAreNot(t)
m = toy([-.2 -2;2 -.2],[1;0],[1 0],0,"ELASTIC"); n = m; T = diag([100 .01]);
n.A = T*m.A/T; n.B = T*m.B; n.C = m.C/T;
r = ase_spectrum(m); s = ase_spectrum(n);
verifyEqual(t,sort(r.poles.ResidueFro),sort(s.poles.ResidueFro),'RelTol',1e-9);
verifyGreaterThan(t,abs(norm(r.poles.ControlNorm)-norm(s.poles.ControlNorm)),1);
end

function testMIMORetainsChannelSeparation(t)
m = toy(diag([-1 -2]),eye(2),eye(2),zeros(2),"ELASTIC"); r = ase_spectrum(m);
verifyEqual(t,sort(r.gramianSingularValues.HankelSV),[.25;.5],'AbsTol',1e-12);
verifySize(t,r.residueByChannel,[2 4]);
verifyEqual(t,sum(r.residueByChannel,1),[1 0 0 1],'AbsTol',1e-12);
end

function testUnstableGramianIsNotFinite(t)
r = ase_spectrum(toy(.1,1,1,0,"RIGID"));
verifyEqual(t,r.stabilityStatus,"UNSTABLE");
verifyEqual(t,r.gramianStatus,"NOT_DEFINED_UNSTABLE_OR_NEUTRAL");
verifyTrue(t,isempty(r.gramianSingularValues)); verifyTrue(t,isnan(r.zetaMinElastic));
end

function testDimensionAndNonfiniteGuards(t)
m = toy(-1,1,1,0,"ELASTIC"); m.B = [1;1];
verifyError(t,@()ase_spectrum(m),'ASE:Dimensions');
m = toy(-1,1,1,0,"ELASTIC"); m.A = NaN; verifyError(t,@()ase_spectrum(m),'ASE:FiniteReal');
end

function testStaticNegativeFeedback(t)
m = toy(-1,1,1,0,"ELASTIC"); c = ase_feedback(m,2,1);
verifyEqual(t,c.A,-3,'AbsTol',1e-12); verifyEqual(t,c.B,1,'AbsTol',1e-12);
verifyEmpty(t,c.referencePoles);
end

function testDynamicFeedbackWithDirectTermsAndGust(t)
m = toy(-2,1,3,.2,"ELASTIC"); m.Bw = 2; m.Dw = .1;
K = ss(-4,1,2,.3); c = ase_feedback(m,K,1);
expected = feedback(ss(m.A,m.B,m.C,m.D),K);
w = [.1 1 10]; verifyEqual(t,freqresp(ss(c.A,c.B,c.C,c.D),w),freqresp(expected,w),'AbsTol',1e-11);
for s = 1i*w
    Gu = m.C*((s-m.A)\m.B)+m.D; Gw = m.C*((s-m.A)\m.Bw)+m.Dw;
    actual = c.C*((s*eye(2)-c.A)\c.Bw)+c.Dw;
    verifyEqual(t,actual,Gw/(1+Gu*evalfr(K,s)),'AbsTol',1e-11);
end
end

function testSingularAlgebraicLoop(t)
m = toy(-1,1,1,-1,"ELASTIC");
verifyError(t,@()ase_feedback(m,1,1),'ASE:AlgebraicLoop');
end

function testHiddenUnstablePoleCannotPassMarginGate(t)
m = toy(diag([1 -1]),[0;1],[0 1],0,"UNKNOWN"); r = ase_loop_metrics(m,2,1);
verifyEqual(t,r.internalStability,"UNSTABLE_OR_NEUTRAL");
verifyEqual(t,r.Ms,Inf); verifyFalse(t,r.targetsMet);
end

function testMIMOLoopAtATimeMargins(t)
m = toy(-eye(2),eye(2),eye(2),zeros(2),"ELASTIC");
r = ase_loop_metrics(m,diag([1 2]),[1 2]);
verifyEqual(t,r.internalStability,"STABLE"); verifyEqual(t,r.Ms,1,'AbsTol',1e-5);
verifyEqual(t,r.marginInterpretation,"MIMO_LOOP_AT_A_TIME_ABSOLUTE_DISTANCE");
end

function testSensitivityThresholdIsStrictForOptimization(t)
% G=1/(s+1), K=-1/2 gives stable S=(s+1)/(s+1/2), Ms=2 at DC.
m = toy(-1,1,1,0,"ELASTIC"); r = ase_evaluate(m,struct,-.5,1);
verifyEqual(t,r.loop.Ms,2,'AbsTol',1e-12); verifyFalse(t,r.loop.targetsMet);
verifyGreaterThan(t,r.optimization.g(5),0);
verifyFalse(t,r.optimization.constraints.Satisfied(5));
end

function testNarrowResonancePeakIsNotMissedByFrequencyGrid(t)
G = ss(tf(1,[1 .002 100])); [A,B,C,D] = ssdata(G); m = toy(A,B,C,D,"ELASTIC");
r = ase_loop_metrics(m,1,1,struct('elasticBandsRadS',[9.8 10.2]));
verifyEqual(t,r.elasticPeaks.PeakGainDB,20*log10(50),'AbsTol',.002);
verifyEqual(t,r.elasticPeaks.PeakFrequencyHz,10/(2*pi),'RelTol',1e-3);
verifyGreaterThan(t,r.elasticPeaks.CandidateAttenuationDB,39);
end

function testKnownCovarianceAndNormalizedH2(t)
m = toy(-2,3,4,0,"ELASTIC"); m.Bw = 3; m.Dw = 0;
r = ase_gust_metrics(m,struct('Q',1,'outputScale',1));
verifyEqual(t,r.status,"PASS"); verifyEqual(t,r.covariance,9/4,'AbsTol',1e-12);
verifyEqual(t,r.outputRMS,6,'AbsTol',1e-12); verifyEqual(t,r.H2Normalized,6,'AbsTol',1e-12);
verifyEqual(t,r.H2Normalized,norm(ss(-2,3,4,0),2),'AbsTol',1e-12);
end

function testUnstableHasNoStationaryCovariance(t)
m = toy(.1,1,1,0,"RIGID"); m.Bw = 1; m.Dw = 0;
r = ase_gust_metrics(m,struct('Q',1));
verifyEqual(t,r.status,"UNSTABLE_NO_STATIONARY_COVARIANCE"); verifyEmpty(t,r.covariance);
end

function testWhiteFeedthroughIsInfinite(t)
m = toy(-1,1,1,0,"ELASTIC"); m.Bw = 1; m.Dw = 2;
r = ase_gust_metrics(m,struct('Q',1));
verifyEqual(t,r.status,"INFINITE_WHITE_NOISE_FEEDTHROUGH_VARIANCE"); verifyEqual(t,r.outputRMS,Inf);
end

function testInactiveWhiteFeedthroughDoesNotCreateInfiniteVariance(t)
m = toy(-1,1,1,0,"ELASTIC"); m.Bw = 1; m.Dw = 2;
r = ase_gust_metrics(m,struct('Q',0));
verifyEqual(t,r.status,"PASS"); verifyEqual(t,r.outputRMS,0,'AbsTol',1e-12);
m.Bw = [1 0]; m.Dw = [0 2]; r = ase_gust_metrics(m,struct('Q',diag([1 0])));
verifyEqual(t,r.status,"PASS"); verifyEqual(t,r.outputRMS,1/sqrt(2),'AbsTol',1e-12);
end

function testColoredDirectGustHasFiniteVariance(t)
m = toy(-1,1,0,0,"ELASTIC"); m.Bw = 0; m.Dw = 1;
g = ase_dryden_vertical(100,100,2); g.outputScale = 1;
r = ase_gust_metrics(m,g); verifyEqual(t,r.status,"PASS"); verifyEqual(t,r.outputRMS,2,'AbsTol',1e-10);
end

function testDrydenNormalization(t)
g = ase_dryden_vertical(300,600,4); [A,B,C,D] = ssdata(g.filter);
verifyEqual(t,D,0); verifyEqual(t,sqrt(C*lyap(A,B*B')*C'),4,'AbsTol',1e-11);
verifyError(t,@()ase_dryden_vertical(0,600,4),'ASE:DrydenParameters');
end

function testNegativeNoiseIntensityRejected(t)
m = toy(-1,1,1,0,"ELASTIC"); m.Bw = 1; m.Dw = 0;
verifyError(t,@()ase_gust_metrics(m,struct('Q',-1)),'ASE:NoisePSD');
end

function testSaturationIncludesTrimBiasAndControlProxy(t)
m = toy(-2*eye(2),[1;0],eye(2),zeros(2,1),"ELASTIC"); m.Bw = [.1;.2]; m.Dw = zeros(2,1);
g = struct('Q',1,'deflectionIndices',1,'rateIndices',2,'deflectionLimit',1, ...
    'rateLimit',1,'deflectionBias',.9,'rateBias',0,'controlWeights',[1;2],'controlScales',[.5;1]);
r = ase_gust_metrics(m,g);
verifyEqual(t,r.deflectionConstraint,.05,'AbsTol',1e-12); verifyEqual(t,r.rateConstraint,-.7,'AbsTol',1e-12);
verifyEqual(t,r.saturationStatus,"LIMIT_EXCEEDED"); verifyEqual(t,r.controlActivityProxy,.03,'AbsTol',1e-12);
end

function testGLAUsesRMSRatio(t)
m = toy(-1,1,1,0,"ELASTIC"); m.Bw = 1; m.Dw = 0;
r = ase_evaluate(m,struct,1,1,struct('Q',1));
verifyEqual(t,r.gustReductionPercent,100*(1-1/sqrt(2)),'AbsTol',1e-11);
end

function models = oscillatoryFamily(kinds)
for k = 1:3
    m = toy([k-2 -2;2 k-2],[1;0],[1 0],0,kinds); m.velocity = k;
    models(k) = m; %#ok<AGROW>
end
end

function testFlutterBracketBridgesNeutralPoint(t)
r = ase_speed_scan(oscillatoryFamily("ELASTIC"));
verifyEqual(t,r.flutterVelocity,2,'AbsTol',1e-12); verifyEqual(t,r.flutterFrequencyHz,1/pi,'AbsTol',1e-12);
verifyEqual(t,r.boundaryStatus,"CANDIDATE_BRACKET_NOT_A_VERIFIED_BOUNDARY");
end

function testRigidCrossingIsNotFlutter(t)
r = ase_speed_scan(oscillatoryFamily("RIGID"));
verifyTrue(t,isnan(r.flutterVelocity)); verifyTrue(t,all(r.boundaries.Type=="RIGID_INSTABILITY"));
end

function testRealElasticCrossingIsDivergenceCandidate(t)
for k = 1:3, m(k) = toy(k-2,1,1,0,"ELASTIC"); m(k).velocity = k; end %#ok<AGROW>
r = ase_speed_scan(m); verifyEqual(t,r.divergenceVelocity,2,'AbsTol',1e-12); verifyTrue(t,isnan(r.flutterVelocity));
end

function testInitialInstabilityDoesNotInventBoundary(t)
m = oscillatoryFamily("ELASTIC"); m = m(2:3); m(1).A = m(1).A+eye(2);
m(1).referencePoles = eig(m(1).A); r = ase_speed_scan(m);
verifyEqual(t,r.initialStability,"UNSTABLE"); verifyTrue(t,isnan(r.flutterVelocity));
end

function testBranchTrackingSurvivesFrequencyOrderExchange(t)
for k = 1:2
    w = [2 4]; if k==2, w = fliplr(w); end
    A = blkdiag([-.1 -w(1);w(1) -.1],[-.1 -w(2);w(2) -.1]);
    m(k) = toy(A,ones(4,1),ones(1,4),0,"ELASTIC"); m(k).velocity = k; %#ok<AGROW>
end
r = ase_speed_scan(m); b = r.branches;
id = b.BranchID(b.PointID==1 & abs(b.OmegaRadS-2)<1e-10);
verifyEqual(t,b.OmegaRadS(b.PointID==2 & b.BranchID==id),4,'AbsTol',1e-10);
end

function testAmbiguousIdentitiesDoNotPublishDivergence(t)
m(1) = toy(diag([-1 -2]),eye(2),eye(2),zeros(2),"ELASTIC");
T = [1 -1;1 1]/sqrt(2); m(2) = toy(T*diag([1 2])*T',eye(2),eye(2),zeros(2),"ELASTIC"); m(2).velocity = 2;
r = ase_speed_scan(m); verifyTrue(t,isnan(r.divergenceVelocity));
verifyTrue(t,all(r.branches.Identity(r.branches.PointID==2)=="UNRESOLVED"));
end

function testDifferentBasesAndDuplicateVelocitiesRejected(t)
m = oscillatoryFamily("ELASTIC"); m(2).basisID = "different";
verifyError(t,@()ase_speed_scan(m),'ASE:CommonBasis');
m = oscillatoryFamily("ELASTIC"); m(2).velocity = m(1).velocity;
verifyError(t,@()ase_speed_scan(m),'ASE:SpeedOrder');
end

function testUnknownCrossingIsNotIdentifiedFlutter(t)
m = oscillatoryFamily("UNKNOWN"); r = ase_speed_scan(m);
verifyTrue(t,isnan(r.flutterVelocity));
s = ase_spectrum(m(1)); verifyEqual(t,s.physicalPoleCount,2);
verifyEqual(t,s.unclassifiedPhysicalPoleCount,2); verifyTrue(t,all(s.poles.PhysicalReference));
end

function testFixedVelocityDynamicPressureScan(t)
m = oscillatoryFamily("ELASTIC");
for k = 1:3, m(k).velocity = 100; m(k).dynamicPressure = 1000*k; end
r = ase_speed_scan(m,struct('scanParameter',"dynamicPressure"));
verifyEqual(t,r.flutterDynamicPressure,2000,'AbsTol',1e-9);
verifyTrue(t,isnan(r.flutterVelocity)); verifyEqual(t,r.points.Velocity,repmat(100,3,1));
end

function testRepeatedModesAndUncontrollableStatesStayVisible(t)
m = toy(-eye(2),[1;0],[1 0],0,"ELASTIC"); r = ase_spectrum(m);
verifyEqual(t,r.gramianSingularValues.HankelSV,[.5;0],'AbsTol',1e-12);
verifyTrue(t,all(r.poles.ModalStatus=="NEAR_REPEATED_BASIS_SENSITIVE"));
end

function testMissingInputsStayUnavailableForOptimization(t)
m = toy([-.1 -2;2 -.1],[1;0],[1 0],0,"ELASTIC"); r = ase_evaluate(m);
verifyEqual(t,r.openScan.boundaryStatus,"NOT_IDENTIFIED_SINGLE_POINT");
verifyEqual(t,r.loop.status,"NOT_RUN_CONTROLLER_MISSING");
verifyEqual(t,r.gustOpen.status,"NOT_RUN_GUST_CHANNEL_MISSING");
verifyTrue(t,all(isnan(r.optimization.g(3:end))));
verifyEqual(t,r.optimization.status,"INCOMPLETE_MISSING_INPUTS_OR_IDENTITIES");
end

function testClosedFlutterImprovementUsesIdentifiedBranches(t)
for k = 1:3
    A = [k-2 -2;2 k-2]; point = toy(A,eye(2),eye(2),zeros(2),"ELASTIC");
    point.velocity = k; point.closedReferencePoles = eig(A-.5*eye(2)); point.closedReferenceKinds = ["ELASTIC";"ELASTIC"];
    m(k) = point; %#ok<AGROW>
end
r = ase_evaluate(m,struct,.5*eye(2),[1 2]);
verifyEqual(t,r.openScan.flutterVelocity,2,'AbsTol',1e-12);
verifyEqual(t,r.closedScan.flutterVelocity,2.5,'AbsTol',1e-12);
verifyEqual(t,r.optimization.g(9),-.05,'AbsTol',1e-12);
end

function testOutputIsolationRepeatAndFailureStatus(t)
folder = tempname; mkdir(folder); clean = onCleanup(@()cleanupFolder(folder));
source = fullfile(folder,'source'); mkdir(source); parent = fullfile(folder,'task');
a = ase_prepare_output(parent,source); write(fullfile(a,'foreign.txt'),'keep'); write(fullfile(a,'pole_metrics.csv'),'old');
ase_prepare_output(parent,source); verifyFalse(t,isfile(fullfile(a,'pole_metrics.csv'))); verifyEqual(t,fileread(fullfile(a,'foreign.txt')),'keep');
verifyError(t,@()ase_prepare_output(source,source),'ASE:SourceIsolation');
verifyError(t,@()ase_prepare_output(fullfile(source,'nested'),source),'ASE:SourceIsolation');
write(fullfile(a,'ase_performance.mat'),'stale partial success');
failure = MException('ASE:FixtureFailure','Synthetic failure, not a native run.');
s = ase_export_failure(parent,failure); verifyEqual(t,s.status,"FAIL");
verifyFalse(t,isfile(fullfile(a,'ase_performance.mat')));
verifyEqual(t,string(jsondecode(fileread(fullfile(a,'analysis_summary.json'))).status),"FAIL");
verifyTrue(t,contains(fileread(fullfile(parent,'任务说明.txt')),'FAIL'));
end

function testLoaderUsesZeroBasedPoleIndexField(t)
folder = tempname; mkdir(folder); clean = onCleanup(@()cleanupFolder(folder));
A = diag([-1 -2]); B = eye(2); C = eye(2); D = zeros(2); validated = true;
dynamic_pressure_pa = 10; tau_s = .1; trim_elevator_rad = 0;
save(fullfile(folder,'ase_state_space.mat'),'A','B','C','D','validated','dynamic_pressure_pa','tau_s','trim_elevator_rad');
s = struct('ASE_STATE_SPACE_VALIDATED',true,'ase_status',"ASE_VALIDATED", ...
    'flight',struct('dynamic_pressure_pa',10,'velocity_m_s',100),'mass_properties',struct('mass_kg',1), ...
    'structural_qualification',"ANALYTIC_FIXTURE",'trim_engineering_status',"UNIT_TEST",'aero_boxes',1);
s.ase = struct('state_count',2,'native_pole_count',2,'band_k_min',1e-7,'band_k_max',1, ...
    'actuator_status',"UNIT_TEST",'full_flight_or_closed_loop_validation',"NOT_PERFORMED");
write(fullfile(folder,'analysis_summary.json'),jsonencode(s));
writetable(table([0;1],[-1;-2],[0;0],'VariableNames',{'index','eigenvalue_real','eigenvalue_imag'}),fullfile(folder,'state_space_poles.csv'));
writetable(table([0;1],["ELASTIC_REAL";"ELASTIC_REAL"],["PASS";"PASS"], ...
    'VariableNames',{'state_space_index','native_class','status'}),fullfile(folder,'native_pole_comparison.csv'));
writetable(table(["INPUT";"INPUT";"OUTPUT";"OUTPUT"],["u1";"u2";"y1";"y2"],repmat("1",4,1), ...
    'VariableNames',{'kind','name','units'}),fullfile(folder,'input_output_index.csv'));
writetable(table([1;2],["elevator_angle_increment";"elevator_rate"],'VariableNames',{'index','state'}),fullfile(folder,'state_index.csv'));
m = ase_load_current(folder); verifyEqual(t,m.referencePoles,[-1;-2]); verifyEqual(t,m.deflectionIndices,1);
s.ASE_STATE_SPACE_VALIDATED = false; write(fullfile(folder,'analysis_summary.json'),jsonencode(s));
verifyError(t,@()ase_load_current(folder),'ASE:UnvalidatedSource');
end

function testClosedLoopAndGustExportAreUsable(t)
folder = tempname; mkdir(folder); clean = onCleanup(@()cleanupFolder(folder));
source = fullfile(folder,'source'); mkdir(source); parent = fullfile(folder,'task');
a = ase_prepare_output(parent,source);
m = toy(-1,1,1,0,"ELASTIC"); m.Bw = 1; m.Dw = 0; m.dynamicPressure = 1;
m.validFrequencyRadS = [.01 10]; m.outputNames = "analytic_output"; m.outputUnits = "1";
r = ase_evaluate(m,struct,1,1,struct('Q',1,'outputScale',1));
s = ase_export_results(parent,m,r,struct('sourceDirectory',string(source),'massKg',1,'aeroBoxes',1),struct);
verifyEqual(t,s.nastranCalls,0); verifyEqual(t,s.physicalPoleCount,1);
verifyTrue(t,isfile(fullfile(a,'closed_speed_scan_points.csv')));
verifyTrue(t,isfile(fullfile(a,'loop_bode.png'))); verifyTrue(t,isfile(fullfile(a,'loop_nyquist.png')));
gust = readtable(fullfile(a,'gust_rms.csv'));
verifyEqual(t,gust.OpenRMS,1/sqrt(2),'AbsTol',1e-10);
verifyEqual(t,gust.ClosedRMS,.5,'AbsTol',1e-10);
verifyEqual(t,gust.ReductionPercent,100*(1-1/sqrt(2)),'AbsTol',1e-9);
data = load(fullfile(a,'ase_performance.mat'));
verifyEqual(t,data.metrics.gustComparisonStatus,"COMPARABLE_STATIONARY_RESPONSES");
end

function testProjectDefaultIsIndependentSinglePoint(t)
project = fileparts(fileparts(fileparts(mfilename('fullpath'))));
c = jsondecode(fileread(fullfile(project,'project_config_ase_performance_matlab.json')));
verifyEqual(t,string(c.output_dir),"output/MA37_current_15km_ase_performance_matlab");
verifyEmpty(t,c.controller_file); verifyEmpty(t,c.gust_file);
end

function write(path,text)
fid = fopen(path,'w','n','UTF-8'); clean = onCleanup(@()fclose(fid)); fprintf(fid,'%s',text);
end
function cleanupFolder(folder)
path = char(java.io.File(folder).getCanonicalPath());
temporary = char(java.io.File(tempdir).getCanonicalPath());
assert(strcmpi(fileparts(path),temporary) && ~strcmpi(path,temporary),'ASE:TestCleanup','Refuse unsafe test cleanup.');
if isfolder(path), rmdir(path,'s'); end
end
