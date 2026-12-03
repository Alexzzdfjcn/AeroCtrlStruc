function tests = test_matlab_infrastructure
%TEST_MATLAB_INFRASTRUCTURE Shared cache lifecycle and public IMU contracts.
tests = functiontests(localfunctions);
end

function testSetupAddsOnlyPublicSourceFolders(t)
originalPath = path;
cleanup = onCleanup(@()path(originalPath));
folder = fileparts(fileparts(fileparts(mfilename('fullpath'))));
folder = fullfile(folder,'matlab');
setup_aeroctrlstruc();
entries = string(strsplit(path,pathsep));
for name = ["ase_performance","sixdof","rigid6dof","ase_5s5a","ma37b_multifidelity"]
    verifyTrue(t,any(entries==fullfile(folder,name)));
end
added = setdiff(entries,string(strsplit(originalPath,pathsep)));
verifyFalse(t,any(contains(added,filesep+"private")));
verifyFalse(t,any(contains(added,filesep+"output")));
verifyFalse(t,any(contains(added,filesep+"tests")));
end

function testCacheRestoresConfigurationAndRemovesFiles(t)
before = Simulink.fileGenControl('getConfig');
cleanup = aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep alive until clear below.
active = Simulink.fileGenControl('getConfig');
verifyNotEqual(t,active.CacheFolder,before.CacheFolder);
verifyEqual(t,active.CacheFolder,active.CodeGenFolder);
file = fullfile(active.CacheFolder,'generated.txt');
fid = fopen(file,'w'); fclose(fid);
clear cleanup
verifyFalse(t,isfolder(active.CacheFolder));
verifyEqual(t,Simulink.fileGenControl('getConfig'),before);
end

function testNestedCacheRestoresItsOwner(t)
before = Simulink.fileGenControl('getConfig');
outer = aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep the parent scope alive.
parent = Simulink.fileGenControl('getConfig');
inner = aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Release the child before its parent.
child = Simulink.fileGenControl('getConfig');
verifyNotEqual(t,parent.CacheFolder,child.CacheFolder);
clear inner
verifyEqual(t,Simulink.fileGenControl('getConfig'),parent);
verifyFalse(t,isfolder(child.CacheFolder));
verifyTrue(t,isfolder(parent.CacheFolder));
clear outer
verifyEqual(t,Simulink.fileGenControl('getConfig'),before);
verifyFalse(t,isfolder(parent.CacheFolder));
end

function testCacheRestoresAfterException(t)
before = Simulink.fileGenControl('getConfig');
cache = '';
try
    failWithinCache();
catch failure
    verifyEqual(t,failure.identifier,'AeroCtrlStruc:FixtureFailure');
end
verifyNotEmpty(t,cache);
verifyFalse(t,isfolder(cache));
verifyEqual(t,Simulink.fileGenControl('getConfig'),before);

    function failWithinCache()
        cleanup = aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Unwind with the fixture error.
        active = Simulink.fileGenControl('getConfig');
        cache = active.CacheFolder;
        error('AeroCtrlStruc:FixtureFailure','Intentional cleanup regression.');
    end
end

function testIMUGravityAndLeverArm(t)
S = sensor(); z = zeros(3,1); modes = zeros(2,1); g = [0;0;9.80665];
[gyro,specificForce] = ase5_imu(z,z,g,g,modes,modes,modes,S);
verifyEqual(t,[gyro;specificForce],zeros(6,1),'AbsTol',1e-14);
omega = [.1;-.2;.3]; omegaDot = [.02;.03;-.04];
[~,specificForce] = ase5_imu(omega,omegaDot,z,z,modes,modes,modes,S);
expected = cross(omegaDot,S.imuArmBody)+cross(omega,cross(omega,S.imuArmBody));
verifyEqual(t,specificForce,expected,'AbsTol',1e-14);
end

function testIMURotatedModalResponse(t)
S = sensor(); z = zeros(3,1); eta = [.02;-.01]; etaDot = eta/3; etaDDot = -eta/7;
rotation = S.imuPsiBody*eta;
angle = norm(rotation); axis = rotation/angle;
K = [0 -axis(3) axis(2);axis(3) 0 -axis(1);-axis(2) axis(1) 0];
R = eye(3)-sin(angle)*K+(1-cos(angle))*(K*K);
[gyro,force,acceleration] = ase5_imu(z,z,z,z,eta,etaDot,etaDDot,S);
verifyEqual(t,gyro,R*S.imuPsiBody*etaDot,'AbsTol',1e-14);
verifyEqual(t,force,R*S.imuPhiBody*etaDDot,'AbsTol',1e-14);
verifyEqual(t,acceleration,S.imuPhiBody*etaDDot,'AbsTol',1e-14);
end

function S = sensor()
S = struct('imuArmBody',[2;-.4;.3], ...
    'imuPhiBody',[1 .2;-.3 .4;.1 -.5], ...
    'imuPsiBody',[.1 -.2;.3 .1;-.1 .4]);
end
