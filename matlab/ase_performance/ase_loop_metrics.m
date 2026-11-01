function r = ase_loop_metrics(model, controller, measuredOutputs, options)
%ASE_LOOP_METRICS Classical margins and internal-stability-qualified Ms.
% MIMO allmargin is loop-at-a-time, not a simultaneous robustness proof.
if nargin<4, options = struct; end
o = ase_options(options);
r = struct('status',"NOT_RUN_CONTROLLER_MISSING",'internalStability',"NOT_RUN", ...
    'gainMarginDB',NaN,'phaseMarginDeg',NaN,'Ms',NaN,'MsFrequencyRadS',NaN, ...
    'marginTable',table,'elasticPeaks',table,'targetsMet',false);
if isempty(controller), return; end
[closed,loops] = ase_feedback(model,controller,measuredOutputs); L = loops.input;
if isfield(options,'loopBreak') && string(options.loopBreak)=="output", L = loops.output; end
poles = eig(closed.A); stable = all(real(poles)<-o.stabilityTolerance);
r.internalStability = "UNSTABLE_OR_NEUTRAL";
if stable, r.internalStability = "STABLE"; end
margins = allmargin(L); rows = table; gmAll = []; pmAll = [];
for k = 1:numel(margins)
    gm = margins(k).GainMargin(:); pm = margins(k).PhaseMargin(:);
    gmAll = [gmAll;gm]; pmAll = [pmAll;pm]; %#ok<AGROW>
    for j = 1:numel(gm)
        rows = [rows;table(k,"GAIN",20*log10(gm(j)),margins(k).GMFrequency(j), ...
            'VariableNames',{'Loop','Type','MarginDBOrDeg','FrequencyRadS'})]; %#ok<AGROW>
    end
    for j = 1:numel(pm)
        rows = [rows;table(k,"PHASE",pm(j),margins(k).PMFrequency(j), ...
            'VariableNames',{'Loop','Type','MarginDBOrDeg','FrequencyRadS'})]; %#ok<AGROW>
    end
end
r.marginTable = rows; r.marginInterpretation = "SISO_CLASSICAL";
if size(L,1)==1
    [gm,pm,wcg,wcp] = margin(L);
    r.gainMarginDB = 20*log10(gm); r.phaseMarginDeg = pm;
    r.gainMarginFrequencyRadS = wcg; r.phaseMarginFrequencyRadS = wcp;
else
    r.marginInterpretation = "MIMO_LOOP_AT_A_TIME_ABSOLUTE_DISTANCE";
    r.gainMarginDB = minimumOrInf(abs(20*log10(gmAll)));
    r.phaseMarginDeg = minimumOrInf(abs(pmAll));
end
% norm(sys,Inf) is L-infinity even for unstable sys. Never label that H-inf.
if stable
    S = feedback(ss(eye(size(L,1))),L);
    [r.Ms,r.MsFrequencyRadS] = norm(S,Inf);
else
    r.Ms = Inf;
end
bands = o.elasticBandsRadS;
for k = 1:size(bands,1)
    assert(bands(k,1)>0 && bands(k,2)>bands(k,1),'ASE:FrequencyBand','Invalid elastic resonance band.');
    if isfield(model,'validFrequencyRadS')
        assert(bands(k,1)>=model.validFrequencyRadS(1) && bands(k,2)<=model.validFrequencyRadS(2), ...
            'ASE:OutsideAeroBand','Elastic peak band is outside the validated aerodynamic fit band.');
    end
    [peak,frequency] = getPeakGain(L,1e-4,bands(k,:)); peakDB = 20*log10(peak);
    r.elasticPeaks = [r.elasticPeaks;table(k,frequency/(2*pi),peakDB,max(0,peakDB-o.elasticPeakDB), ...
        'VariableNames',{'Band','PeakFrequencyHz','PeakGainDB','CandidateAttenuationDB'})];
end
r.status = "COMPUTED_MODEL_ONLY";
r.targetsMet = stable && r.gainMarginDB>=o.gainMarginDB && ...
    r.phaseMarginDeg>=o.phaseMarginDeg && r.Ms<o.sensitivityPeak;
if ~isempty(r.elasticPeaks), r.targetsMet = r.targetsMet && all(r.elasticPeaks.PeakGainDB<=o.elasticPeakDB); end
r.loopSystem = L;
r.frequencyScope = "RATIONAL_MODEL_FULL_FREQUENCY_NOT_AERODYNAMIC_CONVERGENCE";
end

function value = minimumOrInf(x)
if isempty(x), value = Inf; else, value = min(x); end
end
