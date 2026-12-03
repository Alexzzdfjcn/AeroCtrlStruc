function R = ase5_body_to_ned(e)
%ASE5_BODY_TO_NED Euler rotation from body FRD to NED; e is in radians.
cp=cos(e(1));sp=sin(e(1));ct=cos(e(2));st=sin(e(2));cy=cos(e(3));sy=sin(e(3));
R=[ct*cy,sp*st*cy-cp*sy,cp*st*cy+sp*sy;ct*sy,sp*st*sy+cp*cy,cp*st*sy-sp*cy;-st,sp*ct,cp*ct];
end
