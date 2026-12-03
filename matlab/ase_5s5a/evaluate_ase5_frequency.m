function result = evaluate_ase5_frequency()
%EVALUATE_ASE5_FREQUENCY Sample/refine elastic-band loop-return gain peaks.
folder=fileparts(mfilename('fullpath'));project=fileparts(fileparts(folder));
analysis=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE','results_analysis');
v=load(fullfile(analysis,'ase_performance.mat'),'loop','E','S');
band=2*pi*[.9*min(v.S.frequencyHz),1.1*max(v.S.frequencyHz)];
peaks=struct([]);sample=cell(2,1);fig=figure('Visible','off','Color','w');
for j=1:2
    other=setdiff(1:3,j);system=feedback(v.loop,eye(2),other,other);system=system(j,j);
    poles=pole(system);poles=poles(imag(poles)>band(1)&imag(poles)<band(2));
    w=logspace(log10(band(1)),log10(band(2)),4000);
    for k=1:numel(poles)
        width=max(abs(real(poles(k))),1e-5);
        w=[w,imag(poles(k))+linspace(-10,10,101)*width]; %#ok<AGROW>
    end
    w=unique(w(w>=band(1)&w<=band(2)));m=abs(squeeze(freqresp(system,w)));
    candidates=find(m(2:end-1)>m(1:end-2)&m(2:end-1)>m(3:end))+1;
    [peak,index]=max(m);frequency=w(index);
    for k=candidates(:)'
        [wr,negative]=fminbnd(@(z)-abs(evalfr(system,1i*z)),w(k-1),w(k+1),optimset('TolX',1e-8,'Display','off'));
        if -negative>peak,peak=-negative;frequency=wr;end
    end
    peaks(j).channel=j;peaks(j).frequencyBandHz=band/(2*pi);
    peaks(j).peakReturnGainDB=20*log10(peak);peaks(j).peakFrequencyHz=frequency/(2*pi);
    peaks(j).targetDB=-6;peaks(j).targetPass=20*log10(peak)<=-6;
    peaks(j).otherLoops='CLOSED';
    peaks(j).method='4000_LOG_POINTS_PLUS_POLE_NEIGHBORHOODS_AND_LOCAL_PEAK_REFINEMENT';
    sample{j}=struct('omega',w,'magnitude',m);
    semilogx(w/(2*pi),20*log10(m));hold on;
end
yline(-6,'k--','-6 dB target');grid on;xlabel('Frequency (Hz)');ylabel('Loop return gain (dB)');
legend('Elevator loop','Aileron loop','Location','best');title('Elastic-band return ratio, other loops closed');
exportgraphics(fig,fullfile(analysis,'ase_elastic_return_gain.png'),'Resolution',200);close(fig);
result=struct('status','NOMINAL_ELASTIC_BAND_SAMPLED_AND_REFINED','peaks',peaks,...
    'globalMaximumMathematicallyCertified',false);
save(fullfile(analysis,'ase_frequency_metrics.mat'),'result','sample');
fid=fopen(fullfile(analysis,'ase_frequency_metrics.json'),'w','n','UTF-8');cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(result,'PrettyPrint',true));disp(result.peaks);
end
