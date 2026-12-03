function [gyro,specificForce,elasticAcceleration] = ase5_imu(omega,omegaDot,accCG,gravityBody,eta,etaDot,etaDDot,S)
%ASE5_IMU Frozen modes, nominally body-aligned sensor and small elastic rotation.
% Acceleration inputs are inertial accelerations expressed in FRD, in m/s^2.
arm=S.imuArmBody(:)+S.imuPhiBody*eta;
rotation=S.imuPsiBody*eta;
C=expm(-ase5_skew3(rotation));
elasticAcceleration=S.imuPhiBody*etaDDot;
acc=accCG+cross(omegaDot,arm)+cross(omega,cross(omega,arm)) ...
    +2*cross(omega,S.imuPhiBody*etaDot)+elasticAcceleration;
specificForce=C*(acc-gravityBody);
gyro=C*(omega+S.imuPsiBody*etaDot);
end
