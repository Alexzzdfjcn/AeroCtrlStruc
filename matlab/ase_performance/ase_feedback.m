function [closed, loops] = ase_feedback(model, controller, measuredOutputs)
%ASE_FEEDBACK Exact negative output feedback u=r-K*y, preserving all states.
% Bw/Dw are propagated through the algebraic loop if explicitly supplied.
if nargin<3, measuredOutputs = 1:size(model.C,1); end
G = ss(model.A,model.B,model.C,model.D);
K = ss(controller); [Ak,Bk,Ck,Dk] = ssdata(K);
assert(K.Ts==0,'ASE:ContinuousController','Use a continuous-time controller.');
Cm = model.C(measuredOutputs,:); Dm = model.D(measuredOutputs,:);
nu = size(model.B,2); ny = numel(measuredOutputs);
assert(isequal(size(Dk),[nu ny]),'ASE:ControllerDimensions','K must map measured outputs to plant inputs.');
F = eye(nu)+Dk*Dm;
assert(rcond(F)>1e-12,'ASE:AlgebraicLoop','Singular or ill-conditioned I+Dk*D.');
Ux = -(F\(Dk*Cm)); Uk = -(F\Ck); Ur = F\eye(nu);
closed = model;
closed.A = [model.A+model.B*Ux, model.B*Uk; Bk*(Cm+Dm*Ux), Ak+Bk*Dm*Uk];
closed.B = [model.B*Ur; Bk*Dm*Ur];
closed.C = [model.C+model.D*Ux, model.D*Uk]; closed.D = model.D*Ur;
closed.referencePoles = []; closed.referenceKinds = strings(0,1);
closed.unmatchedAreAuxiliary = false;
if isfield(model,'closedReferencePoles') && ~isempty(model.closedReferencePoles)
    closed.referencePoles = model.closedReferencePoles;
    closed.referenceKinds = model.closedReferenceKinds;
    closed.unmatchedAreAuxiliary = isfield(model,'unmatchedAreAuxiliary') && model.unmatchedAreAuxiliary;
end
if isfield(model,'basisID'), closed.basisID = string(model.basisID)+"+feedback"; end
if isfield(model,'Bw') && ~isempty(model.Bw)
    assert(isfield(model,'Dw'),'ASE:GustFeedthrough','Explicit Dw is required with Bw.');
    Dmw = model.Dw(measuredOutputs,:); Uw = -(F\(Dk*Dmw));
    closed.Bw = [model.Bw+model.B*Uw; Bk*(Dmw+Dm*Uw)];
    closed.Dw = model.Dw+model.D*Uw;
end
loops = struct('input',K*G(measuredOutputs,:),'output',G(measuredOutputs,:)*K);
end
