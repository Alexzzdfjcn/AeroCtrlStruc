function [evaluations,selected,trajectories] = unpowered_piecewise_xc_search(P,trim,cfg,base)
%UNPOWERED_PIECEWISE_XC_SEARCH 45-point grid and 20 bounded-log local candidate pairs.
[a,b,c]=ndgrid([.25 1 4],[.0625 .25 1],[1 4 16 64 256]);
grid=[a(:) b(:) c(:)]; evaluations=evaluate(grid,"grid",1);
seeds=rankRows(evaluations); seeds=seeds(1:2);
centres=log(grid(seeds,:)); widths=log(2)*ones(2,3);
lower=log([.0625 .015625 .25]); upper=log([16 4 1024]);
best=evaluations(seeds,:);
for round=1:5
    axis=mod(round-1,3)+1; candidates=zeros(4,3);
    for j=1:2
        for direction=1:2
            z=centres(j,:); z(axis)=z(axis)+(2*direction-3)*widths(j,axis);
            candidates(2*j-2+direction,:)=exp(max(lower,min(upper,z)));
        end
    end
    local=evaluate(candidates,"local",height(evaluations)+1);
    evaluations=[evaluations;local]; %#ok<AGROW>
    for j=1:2
        pool=[best(j,:);local(2*j-1:2*j,:)]; order=rankRows(pool);
        if order(1)==1, widths(j,axis)=widths(j,axis)/2;
        else, best(j,:)=pool(order(1),:); centres(j,:)=log(best{j,{'xc_attitude','xc_integral','xc_input'}}); end
    end
end
order=rankRows(evaluations); optimum=evaluations(order(1),:); optimum.mode="optimized";
default=evaluations(all(abs(evaluations{:,{'xc_attitude','xc_integral','xc_input'}}-1)<1e-14,2),:);
default=default(1,:); default.mode="default"; selected=[default;optimum];
trajectories=table();
for j=1:2
    xc=selected{j,{'xc_attitude','xc_integral','xc_input'}};
    d=unpowered_btt_lqi_design(P,trim,cfg,xc);
    [~,history]=unpowered_btt_batch_simulate(P,trim,{d},cfg);
    for trial=1:2
        states=history(:,:,trial); n=size(states,1);
        T=array2table([(0:n-1)'*cfg.dt_s states],'VariableNames', ...
            {'time_s','alpha_rad','beta_rad','p_rad_s','q_rad_s','r_rad_s','phi_rad', ...
            'elevator_rad','elevator_rate_rad_s','aileron_rad','aileron_rate_rad_s','integral_alpha_rad_s','integral_phi_rad_s'});
        T.case=repmat(base.case,n,1); T.Mach=repmat(base.Mach,n,1); T.x_ns_m=repmat(base.x_ns_m,n,1);
        T.mode=repmat(selected.mode(j),n,1); trials=["alpha","roll"]; T.trial=repmat(trials(trial),n,1);
        trajectories=[trajectories;T]; %#ok<AGROW>
    end
end

    function rows=evaluate(weights,stage,start)
        designs=cell(size(weights,1),1); values=cell(size(weights,1),1);
        for ii=1:size(weights,1), designs{ii}=unpowered_btt_lqi_design(P,trim,cfg,weights(ii,:)); end
        sims=unpowered_btt_batch_simulate(P,trim,designs,cfg);
        for ii=1:size(weights,1)
            d=designs{ii}; s=sims(2*ii-1:2*ii); gm=min(d.GM_dB); pm=min(d.PM_deg);
            ok=d.marginPass && all([s.no_saturation]) && all([s.bounded]) && all([s.finite]);
            violation=max(0,(6-gm)/6)+max(0,(45-pm)/45)+max(0,d.sigmaMax)+ ...
                double(~all([s.no_saturation]))+double(~all([s.bounded]))+double(~all([s.finite]));
            r=base; r.mode=stage; r.evaluation_id=start+ii-1;
            r.xc_attitude=weights(ii,1); r.xc_integral=weights(ii,2); r.xc_input=weights(ii,3);
            r.J_Ck=mean([s.J_active]); r.sigma_max_per_s=d.sigmaMax;
            r.GM_min_db=gm; r.PM_min_deg=pm;
            r.GM_e_db=d.GM_dB(1); r.GM_a_db=d.GM_dB(2);
            r.PM_e_deg=d.PM_deg(1); r.PM_a_deg=d.PM_deg(2);
            r.controllability_rank=d.controllabilityRank; r.care_relative_residual=d.careRelativeResidual;
            r.jacobian_relative_difference=d.jacobianRelativeDifference; r.margin_pass=d.marginPass; r.no_saturation=all([s.no_saturation]); r.bounded=all([s.bounded]);
            r.elevator_peak_deg=max([s.elevator_peak_deg]); r.aileron_peak_deg=max([s.aileron_peak_deg]);
            r.elevator_rate_peak_deg_s=max([s.elevator_rate_peak_deg_s]); r.aileron_rate_peak_deg_s=max([s.aileron_rate_peak_deg_s]);
            r.finite=all([s.finite]); r.beta_peak_deg=max([s.beta_peak_deg]); r.phi_peak_deg=max([s.phi_peak_deg]);
            r.alpha_min_deg=min([s.alpha_min_deg]); r.alpha_max_deg=max([s.alpha_max_deg]);
            r.elevator_min_deg=min([s.elevator_min_deg]); r.elevator_max_deg=max([s.elevator_max_deg]);
            r.crossed_zero_elevator=any([s.crossed_zero_elevator]);
            r.response_elevator_in_sample_interval=all([s.elevator_in_sample_interval]);
            r.negative_secant_extrapolated=r.negative_secant_extrapolated || any([s.negative_secant_extrapolated]);
            if r.negative_secant_extrapolated, r.coverage_status="NO_NEGATIVE_SECANT_EXTRAPOLATED";
            elseif ~r.response_elevator_in_sample_interval, r.coverage_status="ELEVATOR_SAMPLE_EXTRAPOLATED"; end
            r.R1_feasible=ok; r.all_feasible=base.static_feasible && ok; r.R1_violation=violation;
            r.search_status="FEASIBLE";
            if ~ok, r.search_status="NO_FEASIBLE_CONTROLLER_FOUND_AT_THIS_WEIGHT"; end
            values{ii}=r;
        end
        rows=struct2table(vertcat(values{:}));
    end
end

function order=rankRows(rows)
objective=rows.J_Ck; objective(~isfinite(objective))=1e6;
[~,order]=sortrows([~rows.R1_feasible,rows.R1_violation,objective],[1 2 3]);
end
