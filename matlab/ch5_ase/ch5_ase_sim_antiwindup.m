function intErr = ch5_ase_sim_antiwindup(u, S)
%CH5_ASE_SIM_ANTIWINDUP Simulink callback for LQI integral error with clamping.
%   u = [ref_2(2); dxr_meas_6(6); u_raw_2(2); u_cmd_sat_2(2); u_pos_2(2); u_vel_2(2)] (16 x 1)
ref2 = u(1:2);
dxrMeas = u(3:8);
uRaw = u(9:10);
uCmd = u(11:12);
pos = u(13:14);
vel = u(15:16);

intErr = ref2 - [dxrMeas(1); dxrMeas(6)];
% Only clamp when actually saturated (preserve exact linear behavior at trim/small-signal!)
blocked = uRaw - uCmd;
rateLimit = S.rateLimit;
wn = S.wn;
zeta = S.zeta;
acc = wn^2 * (uCmd - pos) - 2 * zeta * wn * vel;
rateContact = (abs(vel) >= rateLimit - 1e-12) & (vel .* acc > 0);
rateBlocked = rateContact & ((uRaw - pos) .* vel > 0);
blocked = blocked + rateBlocked .* (uRaw - pos);
if any(abs(blocked) > 1e-12)
    K = S.K;
    for k = 1:2
        eff = -K(:, 6 + k) * intErr(k);
        if any(eff .* blocked > 1e-12)
            intErr(k) = 0;
        end
    end
end
end
