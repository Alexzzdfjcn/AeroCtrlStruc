function [Y,coverage,cy] = rtm_predict(model,x,kind)
%RTM_PREDICT Smooth mass-conserving SPD queries without high-fidelity holdout use.
if nargin<3, kind="smooth"; end
d=model.data; validateattributes(x,{'double'},{'2d','ncols',3,'real','finite'});
assert(all(x>=d.lower-1e-9 & x<=d.upper+1e-9,'all'),'RTM:Bounds','Morph coordinates outside box.');
u=2*(x-d.lower)./(d.upper-d.lower)-1; n=size(x,1); nSamples=size(d.u,1);
geom=zeros(n,12); aero=zeros(n,105);
gm=model.geometry; lm=model.low; cm=model.correction; branches=model.selected_branch;
if kind=="holdout"
    gm=model.hold_geometry; lm=model.independent; cm=model.validation_correction;
    branches=model.validation_branch;
end
distance=zeros(n,nSamples);
for j=1:n, distance(j,:)=sqrt(sum((d.u-u(j,:)).^2,2))'; end
[nearest,index]=min(distance,[],2);
for j=1:12, geom(:,j)=universal_kriging_predict(gm{j},u); end
for j=1:105
    if branches(j)=="direct_hf"
        aero(:,j)=rtm_regression("predict",cm{j},u,[]);
    else
        lf=universal_kriging_predict(lm{j},u);
        aero(:,j)=lf+rtm_regression("predict",cm{j},u,lf);
    end
end
if kind=="true"
    assert(all(nearest<1e-10)); aero=d.high(index,:); geom=d.geometry(index,:);
    assert(all(isfinite(aero),'all'));
end
Y=zeros(n,117); Y(:,1)=d.bare_mass_kg; Y(:,2)=geom(:,1); Y(:,3)=geom(:,3);
Y(:,4:6)=geom(:,10:12); cy=geom(:,2);
for j=1:n
    a=geom(j,4:9); L=[exp(a(1)) 0 0;a(4) exp(a(2)) 0;a(5) a(6) exp(a(3))]; I=L*L';
    Y(j,7:12)=[I(1,1) I(2,2) I(3,3) I(1,2) I(1,3) I(2,3)];
end
Y(:,13:117)=aero;
sites=d.u; if kind=="holdout", sites=sites(~ismember(d.ids,d.val_ids),:); end
DT=delaunayTriangulation(sites); inside=~isnan(pointLocation(DT,u));
coverage=table(d.ids(index),nearest,inside,VariableNames=["nearest_sample_id","nearest_distance_u","inside_training_hull"]);
end
