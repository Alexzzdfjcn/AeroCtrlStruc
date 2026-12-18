function cases = ch5_rt_inherited_reference(configPath)
%CH5_RT_INHERITED_REFERENCE Read frozen Ch4 gains, mass, trim and native rigid aero.
arguments
    configPath (1,1) string
end
config = jsondecode(fileread(configPath));
handoff = jsondecode(fileread(config.handoff));
mainRoot = fullfile(fileparts(config.ch4_root),'AeroCtrlStruc');
addpath(fullfile(mainRoot,'matlab/rt_morph_coopt'));
addpath(fullfile(mainRoot,'matlab/rigid6dof'));
loaded = load(fullfile(mainRoot,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'),'model');
ch3 = loaded.model;
step9Root = fullfile(config.ch4_root,'output/MA37B_RT_Ch4_Static_Aeroelastic/step9_aero_backsub/results_analysis');
native = jsondecode(fileread(fullfile(step9Root,'step9_stage_b_matlab_input.json')));
staticInput = jsondecode(fileread(fullfile(config.ch4_root, ...
    'output/MA37B_RT_Ch4_Static_Aeroelastic/step8_backsubstitution/step8_native_backsub_inputs.json')));
strategyNames = ["M00_ref_on_S","P_F_S_star_knee","P_M_S_star_knee"];
cases = cell(3,5);
for strategy = 1:3
    rows = handoff.strategies.(strategyNames(strategy)).per_mach;
    for k = 1:5
        h = rows(k);
        if strategy == 1
            xm = [h.x_m.m_wing_SF_deg,h.x_m.m_wing_TW_deg,h.x_m.m_wing_HL];
            [Y,~,cy] = rtm_predict(ch3,xm,"smooth");
            [matrix,even] = rtm_aero(Y(12+(k-1)*21+(1:21)),Y, ...
                reshape(h.native_cg_basic_m,1,3)-[Y(2),cy,Y(3)]);
            a0 = ch3.data.alpha(k);
            reference = [Y(4),Y(5),Y(6)];
            source = "Ch3 frozen corrected rigid model at M00, exact Ch4 native mass/CG transfer";
        else
            matches = string({native.cases.config_name}) == "PF_S_star";
            if strategy == 3
                matches = startsWith(string({native.cases.config_name}),"PM_");
            end
            ix = find(matches & abs([native.cases.Mach]-h.Mach)<1e-8);
            assert(isscalar(ix),'Ch5RT:RigidSource','Missing unique native rigid record.');
            e = native.cases(ix);
            origin = reshape(e.moment_origin_basic_m,1,3);
            Yscale = [e.bare_mass_kg,origin(1),origin(3),e.sref_m2,e.cref_m,e.bref_m,zeros(1,6)];
            [matrix,even] = rtm_aero(reshape(e.native_aero,1,21),Yscale,reshape(h.native_cg_basic_m,1,3)-origin);
            a0 = deg2rad(e.alpha_ref_deg);
            reference = [e.sref_m2,e.cref_m,e.bref_m];
            source = "Ch4 Step9 native Fluent rigid coefficients, odd/even rudder and exact CG transfer";
        end
        matrix = reshape(matrix,6,6);
        condition = config.conditions(k);
        P = struct('mass',h.native_mass_kg,'g',9.80665,'nz',condition.n_z,'speed',condition.speed_m_s, ...
            'qS',condition.q_nom_Pa*reference(1),'scale',[reference(3);reference(2);reference(3)], ...
            'I',h.native_I_frd_kg_m2,'invI',h.native_I_frd_kg_m2\eye(3), ...
            'C0',matrix(:,1)-matrix(:,2)*a0,'angleGain',matrix(:,2:3), ...
            'controlGain',matrix(:,4:6),'rudderEvenGain',even(:),'mach',h.Mach);
        se = staticInput.strategies.(strategyNames(strategy)).per_mach(k);
        delta = [se.dC_el_alpha(:),se.dC_el_beta(:),se.dC_el_de(:),se.dC_el_da(:),se.dC_el_dr(:)];
        delta(:,5) = [0;(se.eta_dr_caero-1)*matrix(2,6);0; ...
            (se.eta_dr_roll_caero-1)*matrix(4,6);0;(se.eta_dr_caero-1)*matrix(6,6)];
        delta([2 4 6],[1 3]) = 0;
        delta([1 3 5],[2 4 5]) = 0;
        staticP = P;
        staticP.angleGain = P.angleGain+delta(:,1:2);
        staticP.controlGain = P.controlGain+delta(:,3:5);
        trim = struct('x',[deg2rad(h.native_trim_alpha_deg);zeros(5,1)], ...
                      'u',[deg2rad(h.native_trim_elevator_deg);0;0]);
        equilibriumOffset = rtm_rhs(trim.x,trim.u,P);
        linear = rtm_linearize(P,trim);
        % Frozen equilibrium includes the native static elastic prestress; retain its constant wrench.
        rigid = struct('A',linear.A,'B',linear.B,'mass',P.mass,'I',P.I,'speed',P.speed,'mach',P.mach, ...
            'trim_x',trim.x,'trim_deg',rad2deg(trim.u),'rhs',@(x,u) rtm_rhs(x,u,P)-equilibriumOffset, ...
            'source',source,'equilibrium_constant_offset_per_s',equilibriumOffset,'P',P);
        name = "M00_ref_S";
        if strategy == 2
            name = "PF_S_star";
        elseif strategy == 3
            name = "PM_S_star_Ma"+replace(string(h.Mach),".","p");
            if any(h.Mach == [4 8 12])
                name = name+"p0";
            end
        end
        cases{strategy,k} = struct('case_name',name,'strategy',strategyNames(strategy),'mach',h.Mach, ...
            'rigid',rigid,'weights',reshape(h.weights,1,8),'K',h.K_3_by_8,'condition',condition, ...
            'eta_delta',[h.native_eta_de,h.native_eta_da,h.native_eta_dr], ...
            'trim_stress_Pa',h.native_2p5g_stress_p995_mpa*1e6/2.5,'handoff',h,'static_P',staticP);
    end
end
end
