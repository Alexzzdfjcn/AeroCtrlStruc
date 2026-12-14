function [values,coverage] = morph_ch3_predict(model,x,kind)
%MORPH_CH3_PREDICT Batch continuous outputs and geometric coverage, no targets.
% kind='smooth' (61 training sites) or 'holdout' (57 sites). Other kinds
% ('stage1','cbaero','fluent_only','true') require exact original sample sites.
if nargin<3, kind="smooth"; end
d=model.data; validateattributes(x,{'double'},{'2d','ncols',3,'finite','real'});
assert(all(x>=d.lower-1e-10 & x<=d.upper+1e-10,'all'),'MorphCh3:Bounds','Morph coordinates outside bounds.');
u=2*(x-d.lower)./(d.upper-d.lower)-1;
distance=zeros(size(u,1),size(d.u,1));
% Direct subtraction retains exact zero for native sample identity checks.
for j=1:size(u,1), distance(j,:)=sqrt(sum((d.u-u(j,:)).^2,2))'; end
[nearest,index]=min(distance,[],2);
normals=d.hull_normals; offsets=d.hull_offsets;
if kind=="holdout"
    train=d.u(ismember(d.ids,model.holdout_training_ids),:); facets=convhulln(train);
    normals=cross(train(facets(:,2),:)-train(facets(:,1),:),train(facets(:,3),:)-train(facets(:,1),:),2);
    normals=normals./sqrt(sum(normals.^2,2)); offsets=sum(normals.*train(facets(:,1),:),2);
    reverse=normals*mean(train,1)'>offsets; normals(reverse,:)=-normals(reverse,:); offsets(reverse)=-offsets(reverse);
end
inside=all(u*normals'<=offsets'+1e-10,2);
coverage=table(d.ids(index),nearest,inside,'VariableNames',{'nearest_sample_id','nearest_distance_u','inside_training_hull'});
if kind=="smooth" || kind=="holdout"
    values=morph_ch3_regression("predict",model.(kind),u,zeros(size(u,1),0));
else
    assert(all(nearest<1e-10),'MorphCh3:SampleOnly','This comparison model is defined only at original samples.');
    switch kind
        case "stage1", aero=model.corrected(index,:);
        case "cbaero", aero=d.low(index,:);
        case "fluent_only", aero=model.fluent_only(index,:);
        case "true", aero=d.high(index,:);
        otherwise, error('MorphCh3:ModelKind','Unknown model kind.');
    end
    assert(all(isfinite(aero),'all'),'MorphCh3:MissingTruth','Fluent truth is not available at this site.');
    values=[aero d.geometry(index,:)];
end
end
