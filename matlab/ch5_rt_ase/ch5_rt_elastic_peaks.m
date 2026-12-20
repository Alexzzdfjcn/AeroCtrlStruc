function result = ch5_rt_elastic_peaks(loop, frequency, modalPoles)
%CH5_RT_ELASTIC_PEAKS Resolve narrow physical poles and partial-loop return peaks.
arguments
    loop
    frequency (:,1) double {mustBePositive}
    modalPoles (:,1) double = zeros(0,1)
end
assert(isequal(size(loop),[3 3]));
frequency = sort(frequency);
band = 2*pi*[.85*frequency(1) 1.15*frequency(end)];
useSchur = isempty(loop.E);
if useSchur
    [Aloop,Bloop,Cloop,Dloop] = ssdata(loop);
    [Uloop,Tloop] = schur(Aloop,'complex');
    Bt = Uloop'*Bloop;
    Ct = Cloop*Uloop;
    InLoop = eye(size(Tloop,1));
    utOpts = struct('UT',true);
    loopPoles = diag(Tloop);
else
    loopPoles = pole(loop);
end
allPoles = [modalPoles; loopPoles];
allPoles = allPoles(imag(allPoles) >= .95*band(1) & imag(allPoles) <= 1.05*band(2));
% Keep only lightly damped poles in the elastic band and deduplicate near-identical centers.
rawCenters = [2*pi*frequency; imag(allPoles)];
rawWidths = [1e-4*ones(numel(frequency),1); max(abs(real(allPoles)),1e-4)];
[rawCenters,order] = sort(rawCenters);
rawWidths = rawWidths(order);
centers = zeros(0,1);
widths = zeros(0,1);
for j = 1:numel(rawCenters)
    if isempty(centers) || abs(rawCenters(j)-centers(end)) > 1e-3*centers(end)
        centers(end+1,1) = rawCenters(j); %#ok<AGROW>
        widths(end+1,1) = rawWidths(j); %#ok<AGROW>
    else
        widths(end) = min(widths(end),rawWidths(j));
    end
end
samples = cell(numel(centers)+1,1);
samples{1} = logspace(log10(band(1)),log10(band(2)),320);
offsets = unique([-logspace(1.2,3.5,6) -8 -4 -2 -1 -.5 -.25 0 .25 .5 1 2 4 8 logspace(1.2,3.5,6)]);
for j = 1:numel(centers)
    samples{j+1} = centers(j)+widths(j)*offsets;
end
grid = unique([samples{:}]);
grid = grid(grid >= band(1) & grid <= band(2));
value = evaluate(grid);
refined = [];
for metric = 1:4
    peakFloor = max(value(:,metric))*.1;
    maxima = find(value(2:end-1,metric) >= value(1:end-2,metric) & ...
        value(2:end-1,metric) >= value(3:end,metric) & ...
        value(2:end-1,metric) >= peakFloor & ...
        (value(2:end-1,metric) > value(1:end-2,metric)*(1+1e-10) | ...
         value(2:end-1,metric) > value(3:end,metric)*(1+1e-10)))+1;
    for j = maxima'
        if value(j,metric) == 0
            continue
        end
        [location,~] = fminbnd(@(w) -metric_value(w,metric),grid(j-1),grid(j+1), ...
            optimset('TolX',1e-8,'Display','off'));
        refined(end+1) = location; %#ok<AGROW>
    end
end
grid = unique([grid refined]);
value = evaluate(grid);
[peak,index] = max(value,[],1);
edges = [band(1); pi*(frequency(1:end-1)+frequency(2:end)); band(2)];
modePeak = zeros(numel(frequency),4);
modeFrequency = zeros(numel(frequency),4);
for j = 1:numel(frequency)
    ids = find(grid >= edges(j) & grid <= edges(j+1));
    [modePeak(j,:),at] = max(value(ids,:),[],1);
    modeFrequency(j,:) = grid(ids(at));
end
result = struct('L_peak_el_dB',20*log10(peak(1)), ...
    'L_peak_el_channels_dB',20*log10(peak(2:4)), ...
    'peak_rad_s',grid(index),'mode_peaks_dB',20*log10(modePeak), ...
    'mode_peak_rad_s',modeFrequency,'sample_rad_s',grid,'sample_values',value);

    function values = evaluate(w)
        nw = numel(w);
        if useSchur
            response = zeros(3,3,nw);
            for k = 1:nw
                response(:,:,k) = eval_single(w(k));
            end
        else
            response = freqresp(loop,w);
        end
        values = zeros(nw,4);
        others = [2 3; 1 3; 1 2];
        for k = 1:nw
            R = response(:,:,k);
            if any(~isfinite(R),'all')
                values(k,:) = Inf;
                continue
            end
            values(k,1) = max(svd(R));
            for ch = 1:3
                o = others(ch,:);
                M = [1+R(o(1),o(1)) R(o(1),o(2)); R(o(2),o(1)) 1+R(o(2),o(2))];
                detM = M(1,1)*M(2,2)-M(1,2)*M(2,1);
                if abs(detM) > 1e-30
                    invM = [M(2,2) -M(1,2); -M(2,1) M(1,1)]/detM;
                    values(k,ch+1) = abs(R(ch,ch)-R(ch,o)*invM*R(o,ch));
                else
                    values(k,ch+1) = Inf;
                end
            end
        end
    end

    function R = eval_single(wk)
        M = 1i*wk*InLoop-Tloop;
        R = Ct*linsolve(M,Bt,utOpts)+Dloop;
    end

    function score = metric_value(w,metric)
        if useSchur
            R = eval_single(w);
        else
            R = freqresp(loop,w);
        end
        if any(~isfinite(R),'all')
            score = Inf;
            return
        end
        if metric == 1
            score = max(svd(R));
        else
            ch = metric-1;
            o = setdiff(1:3,ch);
            M = eye(2)+R(o,o);
            score = abs(R(ch,ch)-R(ch,o)*(M\R(o,ch)));
        end
    end
end
