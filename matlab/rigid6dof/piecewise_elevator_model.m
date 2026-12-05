function [increment,negativeExtrapolated] = piecewise_elevator_model(P,elevator)
%PIECEWISE_ELEVATOR_MODEL Continuous six-component increment about zero elevator.
delta=reshape(elevator,1,[]);
increment=P.controlGain(:,1)*max(delta,0)+P.elevatorNegativeGain*min(delta,0);
negativeExtrapolated=delta<0 & ~P.negativeSecantAvailable;
end
