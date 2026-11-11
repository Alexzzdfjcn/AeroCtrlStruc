function wrench = sixdof_rigid_wrench(m,mach,alpha,beta,pressure)
%SIXDOF_RIGID_WRENCH CBAERO original XYZ coefficients, moved to structural CG.
c=zeros(6,1);
for k=1:6, c(k)=m.aero{k}(mach,alpha,beta); end
force=pressure*m.sref*c(1:3);
moment=pressure*m.sref*[m.bref;m.cref;m.bref].*c(4:6);
wrench=[force;moment+cross(m.aeroCG-m.cgBasicM,force)];
end
