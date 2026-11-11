function R = sixdof_frame(q)
%SIXDOF_FRAME Scalar-first quaternion, body FRD to local NED.
q = q(:)/norm(q); a=q(1); b=q(2); c=q(3); d=q(4);
R = [1-2*(c*c+d*d),2*(b*c-a*d),2*(b*d+a*c); ...
    2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b); ...
    2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)];
end
