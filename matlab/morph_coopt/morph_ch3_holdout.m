function result = morph_ch3_holdout(model)
%MORPH_CH3_HOLDOUT Twenty held-out conditions, targets never fed back to fitting.
d=model.data; val=d.val_ids+1; names=["True Fluent","CBAERO","Fluent-only","MF Stage-1","MF Stage-2 (57-pt out-of-sample)"];
smooth=morph_ch3_regression("predict",model.holdout,d.u(val,:),zeros(4,0));
predictions={d.high(val,:),d.low(val,:),model.fluent_only(val,:),model.corrected(val,:),smooth(:,1:90)};
entries=cell(4*90*5,1); count=0;
for h=1:4
    for k=1:5
        for t=1:18
            column=(k-1)*18+t; truth=d.high(val(h),column);
            for method=1:5
                count=count+1; value=predictions{method}(h,column); relative=NaN;
                if abs(truth)>1e-12, relative=(value-truth)/abs(truth); end
                entries{count}=struct('sample_id',d.val_ids(h),'case',d.mass_table.case(val(h)), ...
                    'Mach',d.machs(k),'coefficient',d.targets(t),'model',names(method), ...
                    'true_fluent',truth,'prediction',value,'signed_error',value-truth,'absolute_error',abs(value-truth), ...
                    'relative_error',relative,'reference',"M00_REF_BARE_COMMON",'training_fluent_count',12);
            end
        end
    end
end
aero=struct2table(vertcat(entries{:})); closed=cell(4*5*3,1); records=cell(4,5,3); count=0;
kinds=["true","stage1","holdout"]; labels=[names(1) names(4) names(5)];
metrics={'trim_alpha_deg','trim_elevator_deg','SM','Cn_beta_dynamic','LD','J_Ck','GM_min_db','PM_min_deg','elevator_peak_deg', ...
    'pitch_rise_time_90_s','pitch_overshoot_pct','pitch_hold_end_deg','pitch_hold_error_pct','roll_hold_end_deg','roll_hold_reach_pct'};
for h=1:4
    for k=1:5
        truth=morph_ch3_evaluate(model,d.x(val(h),:),k,"true"); records{h,k,1}=truth;
        for method=1:3
            record=truth;
            if method>1, record=morph_ch3_evaluate(model,d.x(val(h),:),k,kinds(method)); end
            records{h,k,method}=record; predicted=record.selected; actual=truth.selected;
            entry=struct('sample_id',d.val_ids(h),'case',d.mass_table.case(val(h)),'Mach',d.machs(k), ...
                'model',labels(method),'x_ns_m',d.x_ns_m,'comparison',"INDEPENDENT_EQUAL_73_BUDGET_TUNING");
            for j=1:numel(metrics)
                key=metrics{j}; entry.(['true_' key])=actual.(key); entry.(key)=predicted.(key);
                entry.([key '_error'])=predicted.(key)-actual.(key);
            end
            entry.true_R1_feasible=actual.R1_feasible; entry.R1_feasible=predicted.R1_feasible;
            entry.true_fq_pass=actual.fq_pass; entry.fq_pass=predicted.fq_pass;
            entry.R1_feasible_equal=actual.R1_feasible==predicted.R1_feasible;
            entry.true_static_feasible=actual.static_feasible; entry.static_feasible=predicted.static_feasible;
            entry.true_all_feasible=actual.all_feasible; entry.all_feasible=predicted.all_feasible;
            entry.trim_elevator_in_15deg=predicted.trim_elevator_in_15deg;
            entry.response_elevator_in_15deg=predicted.response_elevator_in_15deg;
            entry.response_aileron_in_10deg=predicted.response_aileron_in_10deg;
            entry.true_status=truth.trim.status; entry.predicted_status=record.trim.status;
            entry.xc_attitude=predicted.xc_attitude; entry.xc_integral=predicted.xc_integral; entry.xc_input=predicted.xc_input;
            % Same-controller replay separates model error from retuning effects.
            entry.shared_true_xc_J_Ck=NaN; entry.shared_true_xc_J_Ck_error=NaN;
            entry.shared_true_xc_GM_min_db=NaN; entry.shared_true_xc_PM_min_deg=NaN;
            entry.shared_true_xc_R1_feasible=false;
            entry.shared_true_xc_fq_pass=false;
            if record.trim.status=="CONVERGED" && truth.trim.status=="CONVERGED"
                xc=actual{1,{'xc_attitude','xc_integral','xc_input'}};
                design=morph_ch3_lqi(record.P,record.trim,d.cfg,xc);
                simulation=morph_ch3_batch_simulate(record.P,record.trim,{design},d.cfg);
                entry.shared_true_xc_J_Ck=mean([simulation.J_active]);
                entry.shared_true_xc_J_Ck_error=entry.shared_true_xc_J_Ck-actual.J_Ck;
                entry.shared_true_xc_GM_min_db=min(design.GM_dB); entry.shared_true_xc_PM_min_deg=min(design.PM_deg);
                qualities=morph_ch3_flying_qualities(simulation,d.cfg); entry.shared_true_xc_fq_pass=qualities.fq_pass;
                entry.shared_true_xc_R1_feasible=design.marginPass && all([simulation.no_saturation]) && ...
                    all([simulation.bounded]) && all([simulation.finite]) && qualities.fq_pass;
            end
            count=count+1; closed{count}=entry;
        end
    end
    if d.options.verbose, fprintf('MORPH_CH3 Holdout M%02d completed (%d/4).\n',d.val_ids(h),h); end
end
result=struct('aero',aero,'closedloop',struct2table(vertcat(closed{:})),'records',{records});
end
