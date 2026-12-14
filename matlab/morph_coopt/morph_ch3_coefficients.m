function result = morph_ch3_coefficients(value,reference,bareReference)
%MORPH_CH3_COEFFICIENTS Pack 18 targets or reconstruct a conservative 6x5x2 pair.
% Order: CX0,CZ0,Cm0, CXa,CZa,Cma, CYb,Clb,Cnb,
% CXde+,CZde+,Cmde+, CYda,Clda,Cnda, CXde-,CZde-,Cmde-.
ix=[1 3 5 7 9 11 20 22 24 13 15 17 26 28 30];
if isequal(size(value),[6 5 2])
    positive=value(:,:,1); negative=value(:,:,2);
    result=[reshape(positive(ix),1,15) reshape(negative([13 15 17]),1,3)];
    return
end
validateattributes(value,{'double'},{'finite','numel',18});
pair=zeros(6,5,2); pair(ix)=value(1:15);
pair(:,:,2)=pair(:,:,1); pair([13 15 17]+30)=value(16:18);
if nargin>=3
    % Reference transfer creates lateral offsets determined by the bare CG.
    for side=1:2
        bare=morph_common_reference(pair(:,:,side),reference,bareReference);
        sparse=zeros(6,5); sparse(ix)=bare(ix);
        pair(:,:,side)=morph_common_reference(sparse,bareReference,reference);
    end
end
result=pair;
end
