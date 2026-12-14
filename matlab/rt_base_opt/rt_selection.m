function result = rt_selection(reps,front,models,data,reference,cfg)
%RT_SELECTION Full representative evaluation then sampled feasible-station knee.
folder=fullfile(cfg.output_dir,'stage3_r1_3ch_selection'); rows=cell(0,1); cases=cell(0,1);
for j=1:height(reps)
    point=reps{j,1:4}; fprintf('R1 representative %s\n',reps.strategy(j));
    [part,partCases]=evaluatePoint(point,reps.strategy(j)); rows=[rows;part]; cases=[cases;partCases]; %#ok<AGROW>
end
representativeRows=vertcat(rows{:}); writetable(representativeRows,fullfile(folder,'representative_closed_loop.csv'));
save(fullfile(folder,'representative_cases.mat'),'cases','representativeRows','-v7');
knee=find(reps.strategy=="NSGA2_Knee"); geometry=reps{knee,1:3}; exactStation=reps.x_ns_m(knee);
scan=table; scanCases=cell(0,1); warm=cell(5,1); selected=[];
% Adjacent front geometries are ordered by normalized objective distance.
distance=vecnorm((front{:,1:3}-geometry)./[2000 500 1000],2,2);
[~,order]=sort(distance); candidates=[geometry;front{order,1:3}]; candidates=unique(candidates,'rows','stable');
for g=1:size(candidates,1)
    geometry=candidates(g,:); Y=rt_predict(models,geometry); cy=rt_cg_y(data,geometry);
    stations=unique([(6.85:.05:11.50)';exactStation]);
    if cfg.smoke_mode, stations=exactStation; end
    YY=repmat(Y,numel(stations),1); static=rt_evaluate(YY,stations,data,reference,cy);
    for j=1:numel(stations)
        feasible=static.V(j)==0 && static.peak(j)<=15;
        name="Knee_scan_g"+g+"_"+compose('%.6f',stations(j));
        scanRow=table(g,geometry(1),geometry(2),geometry(3),stations(j),static.KA(j),static.peak(j),feasible,false, ...
            VariableNames=["geometry_candidate","Lhead_mm","Hbody_mm","Wbody_mm","x_ns_m","KA","peak_de_deg","static_sample_feasible","all_r1_pass"]);
        if feasible
            [part,partCases]=evaluatePoint([geometry stations(j)],name,warm);
            T=vertcat(part{:}); scanRow.all_r1_pass=all(T.r1_pass); scanCases=[scanCases;partCases]; %#ok<AGROW>
            for k=1:5, warm{k}=partCases{k}.design.weights; end
            rows=[rows;part]; %#ok<AGROW>
        end
        scan=[scan;scanRow]; %#ok<AGROW>
        if feasible, fprintf('scan g%d xns %.5f KA %.6f de %.4f R1=%d\n',g,stations(j),static.KA(j),static.peak(j),scanRow.all_r1_pass); end
    end
    writetable(scan,fullfile(folder,'xns_scan.csv'));
    feasible=find(scan.all_r1_pass & scan.geometry_candidate==g);
    if ~isempty(feasible)
        ix=rt_knee(scan.KA(feasible),scan.peak_de_deg(feasible),scan.x_ns_m(feasible)); selected=scan(feasible(ix),:); break;
    end
    if cfg.smoke_mode, break; end
end
allRows=vertcat(rows{:}); writetable(allRows,fullfile(folder,'all_closed_loop.csv'));
result=struct('status',"NO_FULLY_FEASIBLE_STATION",'adopted',struct,'solver_calls',0, ...
    'representative_count',height(reps),'scan_count',height(scan),'fully_feasible_stations',sum(scan.all_r1_pass), ...
    'max_abs_cg_y_m',data.max_abs_cg_y_m);
if ~isempty(selected)
    point=selected{1,2:5}; selectedWarm=cell(5,1);
    label="Knee_scan_g"+selected.geometry_candidate+"_"+compose('%.6f',point(4));
    for k=1:5
        index=find(cellfun(@(c)c.row.strategy==label && c.row.Mach==data.mach(k),scanCases));
        assert(isscalar(index)); selectedWarm{k}=scanCases{index}.design.weights;
    end
    [part,adoptedCases]=evaluatePoint(point,"Adopted_RT_Knee",selectedWarm);
    adopted=vertcat(part{:}); assert(all(adopted.r1_pass));
    [part,comparisonCases]=evaluatePoint([0 0 0 point(4)],"Shape0_at_adopted_xns",selectedWarm); comparison=vertcat(part{:});
    writetable([adopted;comparison],fullfile(folder,'selected_closed_loop.csv'));
    result.status="COMPLETED"; result.adopted=table2struct(selected);
    result.adopted.core_metrics=table2struct(adopted);
    exportTrajectories([adoptedCases;comparisonCases]);
    save(fullfile(folder,'selected_cases.mat'),'adoptedCases','comparisonCases','-v7');
end
save(fullfile(folder,'selection.mat'),'scan','scanCases','allRows','selected','result','-v7');

    function [parts,caseParts]=evaluatePoint(point,label,warmWeights)
        if nargin<3, warmWeights=cell(5,1); end
        Yp=rt_predict(models,point(1:3)); cyp=rt_cg_y(data,point(1:3)); st=rt_evaluate(Yp,point(4),data,reference,cyp);
        parts=cell(5,1); caseParts=parts;
        for kk=1:5
            [P,tr]=rt_case(Yp,point(4),cyp,data,kk,st);
            [r,d]=rt_control_search(P,tr,cfg,warmWeights{kk});
            r.strategy=label; r.Mach=data.mach(kk); r.x_ns_m=point(4); r.KA=st.KA; r.LD=st.LD(kk); r.LD_ratio=st.ratio(kk);
            r.trim_alpha_deg=st.alpha(kk); r.trim_elevator_deg=st.elevator(kk); r.SM=st.SM(kk); r.Cn_beta_dynamic=st.dynamic(kk);
            r.LCDP=st.LCDP(kk); r.detLN=st.detLN(kk); r.static_feasible=st.V==0; r.trim_sample_covered=st.peak<=15;
            r.r1_pass=r.r1_pass && r.static_feasible; r.mass_kg=st.mass; r.rhs_residual=tr.rhs_residual;
            r.K_json=string(jsonencode(d.K));
            for ww=1:8, r.("weight_"+ww)=d.weights(ww); end
            parts{kk}=struct2table(r); caseParts{kk}=struct('P',P,'trim',tr,'design',d,'row',r);
            fprintf('  Ma %.1f J %.4f pitch90 %.3f roll90 %.3f under %.3f pass %d\n',data.mach(kk),r.J_Ck,r.pitch_t90_s,r.roll_t90_s,r.roll_undershoot_deg,r.r1_pass);
        end
    end
    function exportTrajectories(chosen)
        trajectories=cell(2*numel(chosen),1); zerosRows=cell(numel(chosen),1);
        for ii=1:numel(chosen)
            c=chosen{ii}; [~,history]=rt_simulate(c.P,c.trim,c.design.K,cfg); time=(0:cfg.dt:cfg.duration)';
            for trial=1:2
                h=history(:,:,trial); T=array2table([time,h(:,1:6),h(:,[7 9 11])],VariableNames= ...
                    ["time_s","alpha_rad","beta_rad","p_rad_s","q_rad_s","r_rad_s","phi_rad","elevator_rad","aileron_rad","rudder_rad"]);
                T.strategy=repmat(c.row.strategy,numel(time),1); T.Mach=repmat(c.row.Mach,numel(time),1);
                labels=["pitch","roll"]; T.trial=repmat(labels(trial),numel(time),1); trajectories{2*ii-2+trial}=T;
            end
            linear=rt_linearize(c.P,c.trim); C=zeros(2,6); C(1,1)=1; C(2,6)=1;
            z3=tzero(ss(linear.A,linear.B,C,zeros(2,3))); z2=tzero(ss(linear.A,linear.B(:,1:2),C,zeros(2)));
            zerosRows{ii}=struct('strategy',c.row.strategy,'Mach',c.row.Mach, ...
                'three_input_real',real(z3)','three_input_imag',imag(z3)', ...
                'two_input_real',real(z2)','two_input_imag',imag(z2)');
        end
        writetable(vertcat(trajectories{:}),fullfile(folder,'selected_trajectories.csv'));
        writestruct(vertcat(zerosRows{:}),fullfile(folder,'transmission_zeros.json'));
    end
end
