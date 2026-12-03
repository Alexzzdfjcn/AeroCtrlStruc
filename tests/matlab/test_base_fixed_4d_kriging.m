function tests = test_base_fixed_4d_kriging
%TEST_BASE_FIXED_4D_KRIGING Independent conditional-LOO and variance checks.
tests=functiontests(localfunctions);
end

function setupOnce(t)
rng(812,'twister'); X=rand(18,3); y=2+X*[1;2;-1]+.3*sin(6*X(:,1));
t.TestData.model=universal_kriging_fit(X,y);
end

function testBatchMatchesScalar(t)
m=t.TestData.model; [y,s]=universal_kriging_predict(m,m.X(1:4,:));
for j=1:4
    [a,b]=universal_kriging_predict(m,m.X(j,:));
    verifyEqual(t,y(j),a,'AbsTol',1e-11); verifyEqual(t,s(j),b,'AbsTol',1e-9);
end
verifyTrue(t,all(isfinite(s)&s>=0));
end

function testDubruleAgainstDeletedDataKKT(t)
m=t.TestData.model; n=numel(m.y); R=m.L*m.L'; z=(m.y-m.y_mean)/m.y_std;
explicit=zeros(n,1);
for i=1:n
    idx=setdiff(1:n,i); F=m.F(idx,:);
    fit=[R(idx,idx),F;F',zeros(4)]\[z(idx);zeros(4,1)];
    explicit(i)=m.y_mean+m.y_std*[R(i,idx),m.F(i,:)]*fit;
end
verifyEqual(t,m.loo_pred,explicit,'AbsTol',2e-8);
verifyEqual(t,m.loo_rmse,sqrt(mean((explicit-m.y).^2)),'AbsTol',1e-9);
end

function testConstantTarget(t)
m=t.TestData.model; fixed=universal_kriging_fit(m.X,ones(18,1)*9);
[y,s]=universal_kriging_predict(fixed,[0 0 0;1 1 1]);
verifyEqual(t,y,[9;9]); verifyEqual(t,s,[0;0]); verifyEqual(t,fixed.loo_rmse,0);
end

function testAffineTrend(t)
m=t.TestData.model; y=2+m.X*[3;-2;1]; fitted=universal_kriging_fit(m.X,y);
p=universal_kriging_predict(fitted,[.2 .3 .4;.7 .4 .1]);
verifyEqual(t,p,2+[.2 .3 .4;.7 .4 .1]*[3;-2;1],'AbsTol',1e-8);
end

function testHyperparameterBounds(t)
theta=t.TestData.model.log_theta;
verifyTrue(t,all(theta>=[-3 -3 -3 -16]&theta<=[5 5 5 -1]));
end

function testTrendRankRejected(t)
verifyError(t,@() universal_kriging_fit([(1:8)',(1:8)',(1:8)'],(1:8)'), ...
    'UK:TrendRank');
end

function testSavedPhysicalReplayAndBudgets(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
path=fullfile(project,'output','MA37B_Base_fixed_4d_kriging_optimization', ...
    'results_analysis','kriging_4d_opt_results.mat');
assumeTrue(t,isfile(path),'Run the optimization before its artifact regression.');
saved=load(path,'runs','summary','representatives');
assumeTrue(t,isfield(saved,'runs'),'Optimization artifact is incomplete.');
verifyEqual(t,numel(saved.runs),10);
for j=1:2:10
    verifyEqual(t,saved.runs{j}.initial,saved.runs{j+1}.initial);
    verifyEqual(t,saved.runs{j}.evaluations,4000); verifyEqual(t,saved.runs{j+1}.evaluations,4000);
end
verifyLessThan(t,saved.summary.max_search_replay_error,1e-10);
verifyLessThan(t,saved.summary.max_loo_core_error,1e-10);
for j=1:numel(saved.representatives)
    rep=saved.representatives{j};
    if rep.is_optimized
        verifyEqual(t,rep.result.V,0);
        verifyLessThanOrEqual(t,max(abs(rep.result.elevator)),20);
    end
end
end
