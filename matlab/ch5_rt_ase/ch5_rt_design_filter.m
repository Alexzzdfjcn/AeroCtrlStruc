function [F, info] = ch5_rt_design_filter(loop, frequency, options)
%CH5_RT_DESIGN_FILTER Three-channel Butterworth and modal-direction notch rules.
arguments
    loop
    frequency (:,1) double {mustBePositive}
    options.LowpassScale (1,1) double {mustBePositive} = .5
    options.NotchTriggerDB (1,1) double {mustBeFinite} = -6
    options.ModalPoles (:,1) double = zeros(0,1)
    options.Decoupled (1,1) logical = false
    options.RowNormMIMO (1,1) logical = false
    options.LowpassScaleLat (1,1) double = NaN
    options.LowpassScaleRud (1,1) double = NaN
    options.NotchPasses (1,1) double {mustBeInteger,mustBePositive} = 2
    options.NotchDenominatorZeta (1,1) double {mustBePositive} = .20
end
assert(isequal(size(loop),[3 3]));
if ~options.Decoupled
    s = tf('s');
    wc = 2*pi*min(frequency)*options.LowpassScale;
    lp = wc^2/(s^2+sqrt(2)*wc*s+wc^2);
    F = ss(eye(3))*lp;
    triggered = false(numel(frequency),1);
    directions = zeros(3,numel(frequency));
    peaks = ch5_rt_elastic_peaks(F*loop,frequency,options.ModalPoles);
    for j = 1:numel(frequency)
        [level,metric] = max(peaks.mode_peaks_dB(j,:));
        wn = peaks.mode_peak_rad_s(j,metric);
        response = freqresp(F*loop,wn);
        if level >= options.NotchTriggerDB
            if metric == 1
                [vectors,~,~] = svd(response);
                direction = real(vectors(:,1)*exp(-1i*angle(vectors(1,1))));
                if norm(direction) < 1e-8
                    direction = imag(vectors(:,1));
                end
            else
                direction = zeros(3,1);
                direction(metric-1) = 1;
            end
            direction = direction/norm(direction);
            needDB = level - (options.NotchTriggerDB - 6);
            zetaZ = max(.0015, min(.03, .25*10^(-needDB/20)));
            notch = (s^2+2*zetaZ*wn*s+wn^2)/(s^2+.5*wn*s+wn^2);
            projector = direction*direction';
            F = (ss(eye(3)-projector)+ss(projector)*notch)*F;
            triggered(j) = true;
            directions(:,j) = direction;
        end
    end
    F = minreal(F,1e-9,false);
    assert(norm(dcgain(F)-eye(3),'fro') < 1e-8);
    info = struct('triggered',triggered,'directions',directions,'lowpass_rad_s',wc,'elastic_peaks',peaks);
    return
end

lpLat = options.LowpassScaleLat;
if isnan(lpLat)
    lpLat = options.LowpassScale;
end
lpRud = options.LowpassScaleRud;
if isnan(lpRud)
    lpRud = lpLat;
end
assert(isfinite(lpLat) && lpLat > 0 && isfinite(lpRud) && lpRud > 0);
scales = [options.LowpassScale, lpLat, lpRud];
s = tf('s');
wcVec = 2*pi*min(frequency)*scales;
F1 = ss(wcVec(1)^2/(s^2+sqrt(2)*wcVec(1)*s+wcVec(1)^2));
F23 = blkdiag(ss(wcVec(2)^2/(s^2+sqrt(2)*wcVec(2)*s+wcVec(2)^2)), ...
    ss(wcVec(3)^2/(s^2+sqrt(2)*wcVec(3)*s+wcVec(3)^2)));
nModes = numel(frequency);
triggeredLon = false(nModes,1);
triggeredLat = false(nModes,1);
directionsLat = zeros(2,nModes);
zp = options.NotchDenominatorZeta;
peaks = [];
for pass = 1:options.NotchPasses
    Fcur = blkdiag(F1,F23);
    Lcur = Fcur*loop;
    peaks = ch5_rt_elastic_peaks(Lcur,frequency,options.ModalPoles);
    trigThreshold = options.NotchTriggerDB;
    if pass > 1
        trigThreshold = max(options.NotchTriggerDB, -6.2);
    end
    if options.RowNormMIMO
        wnM_all = peaks.mode_peak_rad_s(:,1);
        wnE_all = peaks.mode_peak_rad_s(:,2);
        [lvlLat_all,idxLat_all] = max(peaks.mode_peaks_dB(:,3:4),[],2);
        wnLat_all = peaks.mode_peak_rad_s(sub2ind(size(peaks.mode_peak_rad_s),(1:nModes)',2+idxLat_all));
        Rall = freqresp(Lcur,[wnM_all; wnE_all; wnLat_all]);
    end
    for j = 1:nModes
        % Longitudinal notch acts strictly on channel 1.
        wnE = peaks.mode_peak_rad_s(j,2);
        lvlE = peaks.mode_peaks_dB(j,2);
        wnM = peaks.mode_peak_rad_s(j,1);
        if options.RowNormMIMO
            respM = Rall(:,:,j);
            r1 = 20*log10(max(realmin,norm(respM(1,:),2)));
            resp1e = Rall(:,:,nModes+j);
            r1e = 20*log10(max(realmin,norm(resp1e(1,:),2)));
            if r1e > lvlE
                lvlE = r1e;
            end
            if r1 > lvlE
                lvlE = r1; wnE = wnM;
            end
        else
            r11 = 20*log10(max(realmin,abs(freqresp(F1*loop(1,1),wnM))));
            if r11 > lvlE
                lvlE = r11;wnE = wnM;
            end
        end
        if lvlE >= trigThreshold
            needDB = lvlE - (options.NotchTriggerDB - 6);
            zz = max(1e-3,min(.03,zp*10^(-needDB/20)));
            F1 = minimal_notch_1d(wnE,zz,zp)*F1;
            triggeredLon(j) = true;
        end

        % Lateral-directional 2x2 directional notch stays strictly inside channels [2, 3].
        if options.RowNormMIMO
            lvlLat = lvlLat_all(j);
            idxLat = idxLat_all(j);
            wnLat = wnLat_all(j);
            rlat2 = 20*log10(max(realmin,max(svd(respM(2:3,:)))));
            respL = Rall(:,:,2*nModes+j);
            rlatL = 20*log10(max(realmin,max(svd(respL(2:3,:)))));
            if rlatL > lvlLat
                lvlLat = rlatL;
            end
            useSvd = rlat2 >= lvlLat;
            if useSvd
                lvlLat = rlat2; wnLat = wnM;
            end
        else
            [lvlLat,idxLat] = max(peaks.mode_peaks_dB(j,3:4));
            wnLat = peaks.mode_peak_rad_s(j,2+idxLat);
            rlat2 = 20*log10(max(realmin,max(svd(freqresp(F23*loop(2:3,2:3),wnM)))));
            useSvd = rlat2 >= lvlLat;
            if useSvd
                lvlLat = rlat2;wnLat = wnM;
            end
        end
        if lvlLat >= trigThreshold
            if useSvd
                if options.RowNormMIMO
                    [uvec,~,~] = svd(respM(2:3,:));
                else
                    respLat = freqresp(F23*loop(2:3,2:3),wnLat);
                    [uvec,~,~] = svd(respLat);
                end
                d2 = real(uvec(:,1)*exp(-1i*angle(uvec(1,1))));
                if norm(d2) < 1e-8
                    d2 = imag(uvec(:,1));
                end
            else
                d2 = zeros(2,1);d2(idxLat) = 1;
            end
            d2 = d2/norm(d2);
            needDB = lvlLat - (options.NotchTriggerDB - 6);
            zz = max(1e-3,min(.03,zp*10^(-needDB/20)));
            F23 = minimal_notch_2d(wnLat,zz,zp,d2)*F23;
            triggeredLat(j) = true;
            directionsLat(:,j) = d2;
        end
    end
    if options.RowNormMIMO && pass == options.NotchPasses
        Fcur = blkdiag(F1,F23);
        Lres = Fcur*loop;
        peaks = ch5_rt_elastic_peaks(Lres,frequency,options.ModalPoles);
        if peaks.L_peak_el_dB >= options.NotchTriggerDB
            wnRes = peaks.peak_rad_s(1);
            respRes = freqresp(Lres,wnRes);
            n1 = norm(respRes(1,:),2);
            n23 = max(svd(respRes(2:3,:)));
            needDB = peaks.L_peak_el_dB - (options.NotchTriggerDB - 6);
            zz = max(1e-3,min(.03,zp*10^(-needDB/20)));
            if n1 >= n23
                F1 = minimal_notch_1d(wnRes,zz,zp)*F1;
            else
                [uvec,~,~] = svd(respRes(2:3,:));
                d2 = real(uvec(:,1)*exp(-1i*angle(uvec(1,1))));
                if norm(d2) < 1e-8
                    d2 = imag(uvec(:,1));
                end
                d2 = d2/norm(d2);
                F23 = minimal_notch_2d(wnRes,zz,zp,d2)*F23;
            end
        end
    end
end
% Exact realization without cross-channel minreal distortion; rescale static DC per block if needed.
F1 = balreal(F1);
F23 = balreal(F23);
F1 = F1 / dcgain(F1);
F23 = (dcgain(F23) \ eye(2)) * F23;
F = blkdiag(F1,F23);
assert(norm(dcgain(F)-eye(3),'fro') < 1e-8);
crossResp = freqresp(F,1.0);
assert(norm(crossResp(1,2:3),'fro') < 1e-10 && norm(crossResp(2:3,1),'fro') < 1e-10, ...
    'Ch5RT:FilterCoupling','Decoupled filter leaked across longitudinal/lateral boundary.');
info = struct('decoupled',true,'row_norm_mimo',options.RowNormMIMO,'triggered',triggeredLon|triggeredLat, ...
    'triggered_lon',triggeredLon,'triggered_lat',triggeredLat, ...
    'directions_lat',directionsLat,'lowpass_rad_s',wcVec,'elastic_peaks',peaks);
end

function N = minimal_notch_1d(wn, zz, zp)
% Exact 2-state realization of (s^2 + 2*zz*wn*s + wn^2) / (s^2 + 2*zp*wn*s + wn^2).
Ag = [0, wn; -wn, -2*zp*wn];
bg = [0; wn];
cg = [0, 2*(zz-zp)];
N = ss(Ag,bg,cg,1);
end

function N2 = minimal_notch_2d(wn, zz, zp, d2)
% Minimal 2-state realization of (I2 - d2*d2') + d2*d2'*N(s).
Ag = [0, wn; -wn, -2*zp*wn];
bg = [0; wn];
cg = [0, 2*(zz-zp)];
N2 = ss(Ag,bg*d2',d2*cg,eye(2));
end
