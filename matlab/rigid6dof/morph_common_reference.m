function result = morph_common_reference(matrix,source,target)
%MORPH_COMMON_REFERENCE Conserve the full FRD wrench and alpha expansion origin.
result=matrix;
if source.sref==target.sref && source.cref==target.cref && source.bref==target.bref ...
        && source.alpha0==target.alpha0 && isequal(source.cg(:),target.cg(:))
    return
end
result(:,1)=result(:,1)+result(:,2)*(target.alpha0-source.alpha0);
arm=diag([-1 1 -1])*(source.cg(:)-target.cg(:));
ratio=source.sref/target.sref;
ls=[source.bref;source.cref;source.bref]; lt=[target.bref;target.cref;target.bref];
result(4:6,:)=ratio*(ls.*result(4:6,:)+cross(repmat(arm,1,5),result(1:3,:),1))./lt;
result(1:3,:)=ratio*result(1:3,:);
assert(all(isfinite(result),'all'),'Morph:ReferenceFinite','Nonfinite reference transform.');
end
