function dx = ch5_ase_sim_rigid_rhs(u, S)
%CH5_ASE_SIM_RIGID_RHS Simulink callback for nonlinear unpowered BTT + ASE increment.
%   u = [x_r(6); u_act_pos(2); dx_ase_inc(6)] (14 x 1)
%   S = workspace struct prepared by build_ch5_unpowered_btt_ase_simulink.
xr = u(1:6);
uPos = u(7:8);
dxInc = u(9:14);
P = S.P;
dxRigid = unpowered_btt_rhs(xr, uPos, P);
if S.enableASE
    wStatic = S.wStatic;
    ca = cos(xr(1)); sa = sin(xr(1)); cb = cos(xr(2)); sb = sin(xr(2));
    da = (wStatic(3) * ca - wStatic(1) * sa) / (P.mass * P.speed0 * cb);
    db = (wStatic(2) * cb - (wStatic(1) * ca + wStatic(3) * sa) * sb) / (P.mass * P.speed0);
    dw = P.Ibody \ wStatic(4:6);
    dx = dxRigid + [da; db; dw; 0] + dxInc;
else
    dx = dxRigid;
end
end
