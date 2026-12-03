function trim = base_load_trim(row,options)
%BASE_LOAD_TRIM Solve supplied aerodynamic lift load and CG pitch equilibrium.
% q*S*CL = n_z*m*g and Cm = 0. This is a longitudinal reference condition,
% not the previous thrust-inclusive, straight-level 6DOF trim definition.
trim=struct('status',"NO_ALPHA_ROOT",'alpha_deg',NaN,'elevator_deg',NaN, ...
    'fixed_alpha_elevator_deg',NaN,'fixed_alpha_load_ratio',NaN, ...
    'root_count',0,'CL',NaN,'CD',NaN,'Cm',NaN, ...
    'lift_N',NaN,'target_lift_N',row.n_z*row.('mass (kg)')*9.80665, ...
    'lift_residual_N',NaN,'scaled_lift_residual',NaN,'pitch_residual_Nm',NaN);
if abs(row.Cm_delta_e)<=options.pitch_authority_tolerance
    trim.status="NO_ELEVATOR_PITCH_AUTHORITY"; return
end
alpha0=row.('alpha0 (rad)'); qS=row.('q (Pa)')*row.('Sref (m2)');
de=@(a)-(row.Cm0+row.Cm_alpha*(a-alpha0))/row.Cm_delta_e;
cx=@(a)row.CX0+row.CX_alpha*(a-alpha0)+row.CX_delta_e*de(a);
cz=@(a)row.CZ0+row.CZ_alpha*(a-alpha0)+row.CZ_delta_e*de(a);
cl=@(a)cx(a).*sin(a)-cz(a).*cos(a);
f=@(a)qS*cl(a)/trim.target_lift_N-1;
trim.fixed_alpha_elevator_deg=rad2deg(de(alpha0));
trim.fixed_alpha_load_ratio=qS*cl(alpha0)/(row.('mass (kg)')*9.80665);
grid=deg2rad(linspace(options.alpha_search_bounds_deg(1),options.alpha_search_bounds_deg(2),721));
values=f(grid); roots=grid(abs(values)<1e-12).';
crossings=find(values(1:end-1).*values(2:end)<0);
for j=crossings
    roots(end+1,1)=fzero(f,grid(j:j+1),optimset('TolX',1e-13)); %#ok<AGROW>
end
if isempty(roots), return; end
roots=uniquetol(roots,1e-10); trim.root_count=numel(roots);
[~,nearest]=min(abs(roots-alpha0)); a=roots(nearest); elevator=de(a);
trim.status="LIFT_AND_PITCH_BALANCED";
trim.alpha_deg=rad2deg(a); trim.elevator_deg=rad2deg(elevator);
trim.CL=cl(a); trim.CD=-cx(a)*cos(a)-cz(a)*sin(a);
trim.Cm=row.Cm0+row.Cm_alpha*(a-alpha0)+row.Cm_delta_e*elevator;
trim.lift_N=qS*trim.CL; trim.lift_residual_N=trim.lift_N-trim.target_lift_N;
trim.scaled_lift_residual=trim.lift_residual_N/trim.target_lift_N;
trim.pitch_residual_Nm=qS*row.('Cref (m)')*trim.Cm;
assert(max(abs([trim.scaled_lift_residual,trim.Cm]))<options.trim_residual_tolerance, ...
    'BaseTrim:Residual','Lift or pitch equilibrium exceeds the numerical tolerance.');
end
