function scan = scan_ase5_pressure()
%SCAN_ASE5_PRESSURE Fixed Mach4 standard-atmosphere, fixed hardware/controller.
% Only sample-feasible trimmed points enter the local RFA boundary assessment.
folder=fileparts(mfilename('fullpath'));project=fileparts(fileparts(folder));
analysis=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE','results_analysis');
points=jsondecode(fileread(fullfile(analysis,'pressure_scan_points.json')));
scan=struct([]);
for j=1:numel(points)
    scan(j).point=points(j);scan(j).status='PENDING';
    try
        evalc('[Pq,Lq,Eq,Sq]=ase5_hybrid_parameters(points(j));');
    catch exception
        if strcmp(exception.identifier,'ASE5:FlexDomain')
            scan(j).status='OUTSIDE_STATIC_SAMPLES';continue;
        end
        rethrow(exception);
    end
    [vo,do]=eig(Eq.flightA);[vc,dc]=eig(Eq.closedA);
    scan(j).status='LOCAL_MODEL_EVALUATED';
    scan(j).alphaDeg=rad2deg(atan2(Pq.velocity0(3),Pq.velocity0(1)));
    scan(j).elevatorDeg=rad2deg(Lq.uTrim(1));scan(j).thrustN=Lq.uTrim(3);
    scan(j).trimResidual=Eq.trimResidual;scan(j).tau=Eq.tau;
    scan(j).rootsOpen=diag(do);scan(j).rootsClosed=diag(dc);
    scan(j).physicalVectorsOpen=vo(1:32,:);scan(j).physicalVectorsClosed=vc(1:32,:);
    scan(j).maximumClosedGrowthPerSec=max(real(diag(dc)));
    fprintf('q %.3f kPa H %.3f km alpha %.5f de %.5f max closed %.7g /s\n',...
        Sq.qbar/1000,Pq.altitude0/1000,scan(j).alphaDeg,scan(j).elevatorDeg,scan(j).maximumClosedGrowthPerSec);
end
save(fullfile(analysis,'pressure_scan.mat'),'scan');
end
