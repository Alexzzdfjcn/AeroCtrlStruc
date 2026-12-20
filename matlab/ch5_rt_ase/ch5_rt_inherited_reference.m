function cases = ch5_rt_inherited_reference(configPath)
%CH5_RT_INHERITED_REFERENCE Read frozen Ch4 gains, mass, trim and native rigid aero.
arguments
    configPath (1,1) string
end
config = jsondecode(fileread(configPath));
handoff = jsondecode(fileread(config.handoff));
step9Root = fullfile(config.ch4_root, 'output/MA37B_RT_Ch4_Static_Aeroelastic/step9_aero_backsub/results_analysis');
native = jsondecode(fileread(fullfile(step9Root, 'step9_stage_b_matlab_input.json')));
staticInput = jsondecode(fileread(fullfile(config.ch4_root, ...
    'output/MA37B_RT_Ch4_Static_Aeroelastic/step8_backsubstitution/step8_native_backsub_inputs.json')));
strategyNames = ["M00_ref_on_S", "P_F_S_star_knee", "P_M_S_star_knee"];
cases = cell(3, 5);
for strategy = 1:3
    rows = handoff.strategies.(strategyNames(strategy)).per_mach;
    hw = repmat(struct('total_mass_kg', 0, 'cg_total_basic_m', zeros(3, 1), 'I_total_frd_kg_m2', zeros(3)), 1, 5);
    for k = 1:5
        hw(k).total_mass_kg = rows(k).native_mass_kg;
        hw(k).cg_total_basic_m = rows(k).native_cg_basic_m;
        hw(k).I_total_frd_kg_m2 = rows(k).native_I_frd_kg_m2;
    end
    step8Rows = staticInput.strategies.(strategyNames(strategy)).per_mach;
    if strategy == 1
        xm = [rows(1).x_m.m_wing_SF_deg, rows(1).x_m.m_wing_TW_deg, rows(1).x_m.m_wing_HL];
        entries = ch5_rt_build_reference(config, Hardware=hw, SeedEntries=rows, X_m=xm, ...
            AeroSource="surrogate", TrimMode="fixed", StaticOverlay="step8", Step8Entries=step8Rows, ...
            SetupScratch=false);
    elseif strategy == 2
        entries = ch5_rt_build_reference(config, Hardware=hw, SeedEntries=rows, ...
            AeroSource="native_fluent", NativeCases=native.cases, NativeConfigName="PF_S_star", ...
            TrimMode="fixed", StaticOverlay="step8", Step8Entries=step8Rows, SetupScratch=false);
    else
        entries = ch5_rt_build_reference(config, Hardware=hw, SeedEntries=rows, ...
            AeroSource="native_fluent", NativeCases=native.cases, NativeConfigPrefix="PM_", ...
            TrimMode="fixed", StaticOverlay="step8", Step8Entries=step8Rows, SetupScratch=false);
    end
    for k = 1:5
        h = rows(k);
        e = entries{k};
        name = "M00_ref_S";
        if strategy == 2
            name = "PF_S_star";
        elseif strategy == 3
            name = "PM_S_star_Ma" + replace(string(h.Mach), ".", "p");
            if any(h.Mach == [4 8 12])
                name = name + "p0";
            end
        end
        cases{strategy, k} = struct('case_name', name, 'strategy', strategyNames(strategy), 'mach', h.Mach, ...
            'rigid', e.rigid, 'weights', reshape(h.weights, 1, 8), 'K', h.K_3_by_8, 'condition', e.condition, ...
            'eta_delta', [h.native_eta_de, h.native_eta_da, h.native_eta_dr], ...
            'trim_stress_Pa', h.native_2p5g_stress_p995_mpa*1e6/2.5, 'handoff', h, 'static_P', e.static_P);
    end
end
end
