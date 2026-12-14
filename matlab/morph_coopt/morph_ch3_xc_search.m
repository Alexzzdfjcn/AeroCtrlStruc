function [evaluations,selected] = morph_ch3_xc_search(P,trim,cfg,base)
%MORPH_CH3_XC_SEARCH Wide 49+24 bounded-log search with strict flying qualities.
[a,b,c]=ndgrid([.004 .25 4],[.25 4 64 1024],[.015625 .0625 .25 4]);
grid=[a(:) b(:) c(:);1 1 1]; evaluations=evaluate(grid,"grid",1);
seeds=rankRows(evaluations); seeds=seeds(1:2);
centres=log(grid(seeds,:)); widths=log(2)*ones(2,3);
lower=log([.001 .0625 .004]); upper=log([16 4096 256]); best=evaluations(seeds,:);
for round=1:6
    axis=mod(round-1,3)+1; candidates=zeros(4,3);
    for j=1:2
        for direction=1:2
            z=centres(j,:); z(axis)=z(axis)+(2*direction-3)*widths(j,axis);
            candidates(2*j-2+direction,:)=exp(max(lower,min(upper,z)));
        end
    end
    local=evaluate(candidates,"local",height(evaluations)+1); evaluations=[evaluations;local]; %#ok<AGROW>
    for j=1:2
        pool=[best(j,:);local(2*j-1:2*j,:)]; order=rankRows(pool);
        if order(1)==1, widths(j,axis)=widths(j,axis)/2;
        else, best(j,:)=pool(order(1),:); centres(j,:)=log(best{j,{'xc_attitude','xc_integral','xc_input'}}); end
    end
end
order=rankRows(evaluations); optimum=evaluations(order(1),:); optimum.mode="optimized";
default=evaluations(all(abs(evaluations{:,{'xc_attitude','xc_integral','xc_input'}}-1)<1e-14,2),:);
default=default(1,:); default.mode="default"; selected=[default;optimum];

    function rows=evaluate(weights,stage,start)
        designs=cell(size(weights,1),1); valid=true(size(weights,1),1);
        identifiers=strings(size(weights,1),1);
        for ii=1:size(weights,1)
            try
                designs{ii}=morph_ch3_lqi(P,trim,cfg,weights(ii,:));
            catch exception
                if ~startsWith(exception.identifier,'Unpowered:'), rethrow(exception); end
                valid(ii)=false; identifiers(ii)=string(exception.identifier);
            end
        end
        sims=struct([]); if any(valid), sims=morph_ch3_batch_simulate(P,trim,designs(valid),cfg); end
        values=cell(size(weights,1),1); offset=0;
        for ii=1:size(weights,1)
            r=morph_ch3_control_row(base,weights(ii,:),stage,start+ii-1);
            r.search_status="NUMERICAL_FAILURE:"+identifiers(ii);
            if valid(ii)
                d=designs{ii}; s=sims(offset+(1:2)); offset=offset+2;
                gm=min(d.GM_dB); pm=min(d.PM_deg);
                [qualities,fqViolation]=morph_ch3_flying_qualities(s,cfg);
                for field=fieldnames(qualities)', r.(field{1})=qualities.(field{1}); end
                ok=d.marginPass && all([s.no_saturation]) && all([s.bounded]) && all([s.finite]) && qualities.fq_pass;
                violation=max(0,(6-gm)/6)+max(0,(45-pm)/45)+max(0,d.sigmaMax)+ ...
                    double(~all([s.no_saturation]))+double(~all([s.bounded]))+double(~all([s.finite]))+fqViolation;
                r.J_Ck=mean([s.J_active]); r.sigma_max_per_s=d.sigmaMax;
                r.GM_min_db=gm; r.PM_min_deg=pm; r.GM_e_db=d.GM_dB(1); r.GM_a_db=d.GM_dB(2);
                r.PM_e_deg=d.PM_deg(1); r.PM_a_deg=d.PM_deg(2);
                r.controllability_rank=d.controllabilityRank; r.care_relative_residual=d.careRelativeResidual;
                r.jacobian_relative_difference=d.jacobianRelativeDifference;
                r.margin_pass=d.marginPass; r.no_saturation=all([s.no_saturation]); r.bounded=all([s.bounded]);
                r.elevator_peak_deg=max([s.elevator_peak_deg]); r.aileron_peak_deg=max([s.aileron_peak_deg]);
                r.elevator_rate_peak_deg_s=max([s.elevator_rate_peak_deg_s]); r.aileron_rate_peak_deg_s=max([s.aileron_rate_peak_deg_s]);
                r.finite=all([s.finite]); r.beta_peak_deg=max([s.beta_peak_deg]); r.phi_peak_deg=max([s.phi_peak_deg]);
                r.alpha_min_deg=min([s.alpha_min_deg]); r.alpha_max_deg=max([s.alpha_max_deg]);
                r.elevator_min_deg=min([s.elevator_min_deg]); r.elevator_max_deg=max([s.elevator_max_deg]);
                r.crossed_zero_elevator=any([s.crossed_zero_elevator]);
                r.response_elevator_in_sample_interval=all([s.elevator_in_sample_interval]);
                r.response_elevator_in_15deg=r.response_elevator_in_sample_interval;
                r.response_aileron_in_10deg=r.aileron_peak_deg<=10;
                r.response_elevator_in_40deg=r.elevator_peak_deg<=40;
                r.response_aileron_in_20deg=r.aileron_peak_deg<=20;
                r.negative_secant_extrapolated=r.negative_secant_extrapolated || any([s.negative_secant_extrapolated]);
                if r.negative_secant_extrapolated, r.coverage_status="NO_NEGATIVE_SECANT_EXTRAPOLATED";
                elseif ~r.response_elevator_in_sample_interval, r.coverage_status="ELEVATOR_SAMPLE_EXTRAPOLATED"; end
                r.R1_feasible=ok; r.all_feasible=base.static_feasible && ok; r.R1_violation=violation;
                r.search_status="FEASIBLE";
                if ~ok, r.search_status="NO_FEASIBLE_CONTROLLER_FOUND_AT_THIS_WEIGHT"; end
            end
            values{ii}=r;
        end
        rows=struct2table(vertcat(values{:}));
    end
end

function order=rankRows(rows)
objective=rows.J_Ck; objective(~isfinite(objective))=1e6;
[~,order]=sortrows([~rows.R1_feasible,rows.R1_violation,objective],[1 2 3]);
end
