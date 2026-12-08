function test_multiuser(runDir)
% 用可手算的信道检查干扰、切组开销和门限。再检查丢包、延迟、乱序及功率预算。
p = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(p,'matlab'));
G = repmat([4 4;4 4],1,1,2);
r = multiuser_rates(G,[.5;.5],.9,[1;1]);
assert(max(abs(r-.9*log2(1+2/3)))<1e-12);
r = multiuser_rates(G,[1;1],[.4;.4],[1;2]);
assert(max(abs(r-.4*log2(5)))<1e-12);
[index,t,a,valid] = latest_multiuser_csi([0 .1 .2], ...
    [.14 .12 .22;inf .25 inf;.01 inf inf],.15,.4,.3);
assert(isequal(index,[2;0;1]) && isequal(valid,[true;false;false]));
assert(t(1)==.1 && a(1)==.12 && isnan(t(2)));

stream = RandStream('mt19937ar','Seed',904);
codebook = exp(1i*pi*(0:7)'*(-15:2:15)/16)/sqrt(8);
payload = 1-4/64; floorSE = 1.5; penalty = 2;
methods = ["tdma","independent","joint_risk","hybrid_mrt","hybrid_rzf","alarm_rzf","wide_slnr","grouped_slnr","service_scheduler"];
for n = [1 2 4 8]
    H = randn(stream,n,8,6)+1i*randn(stream,n,8,6);
    for method = methods
        plan = multiuser_precoder(method,H,codebook,payload,floorSE,penalty,1/64);
        groups = unique(plan.groups(plan.groups>0));
        airtime = 0;
        for group = groups.'
            idx = find(plan.groups==group);
            airtime = airtime+plan.airtime(idx(1));
            basis = orth(codebook(:,plan.rfBeams(idx)));
            for f = 1:size(H,3)
                w = plan.directions(:,idx,f);
                assert(norm(w-basis*(basis'*w),'fro')<1e-9);
                assert(abs(sum(vecnorm(w).^2 .* plan.power(idx).')-1)<1e-10);
            end
        end
        assert(all(plan.power(plan.groups==0)==0) && all(plan.airtime(plan.groups==0)==0));
        if method=="service_scheduler"
            mandatory = multiuser_precoder(method,H,codebook,payload,floorSE,penalty,1/64,true(n,1));
            assert(all(mandatory.groups>0));
        end
        assert(abs(airtime+(numel(groups)-1)/64-payload)<1e-12);
        independent = zeros(n,1);
        for u = 1:n
            for f = 1:size(H,3)
                received = abs(H(u,:,f)*plan.directions(:,:,f)).^2.*plan.power.';
                others = plan.groups==plan.groups(u); others(u) = false;
                independent(u) = independent(u)+log2(1+received(u)/(1+sum(received(others))));
            end
        end
        independent = independent.*plan.airtime/size(H,3);
        assert(max(abs(plan.expected-independent))<1e-10);
        utility = @(v) sum(v)-penalty*sum(v<floorSE);
        assert(utility(plan.expected)>=utility(plan.initial)-1e-10);
        if method=="joint_risk" && n==2
            optimum = -inf;
            for i = 1:16
                for j = 1:16
                    paths = abs(pagemtimes(H,codebook(:,[i,j]))).^2;
                    r = multiuser_rates(paths,[.5;.5],payload,[1;1]);
                    optimum = max(optimum,utility(r));
                end
            end
            assert(abs(utility(plan.expected)-optimum)<1e-10);
        end
    end
end
if nargin>0, verify_saved_frame(runDir); end
end

function verify_saved_frame(runDir)
% 用保存的复信道逐用户、逐子带展开内积，再核对原始记录里的预计速率和实际速率。
data = load(fullfile(runDir,'audit_frame.mat'),'audit','codebook');
t = readtable(fullfile(runDir,'trials.csv'),'TextType','string');
cfg = jsondecode(fileread(fullfile(runDir,'run_info.json')));
assert(numel(data.audit)==numel(cfg.methods));
for entry = data.audit
    rows = t(t.cpi==entry.cpi & t.scene==entry.scene & t.users==max(cfg.userCounts) & t.method==entry.method,:);
    rows = sortrows(rows,'user_id');
    rows = rows(entry.ids,:);
    plan = entry.plan;
    assert(isequal(rows.group_id,plan.groups) && isequal(rows.rf_beam,plan.rfBeams));
    fields = {'estimate','actual'};
    expected = [rows.predicted_net_se,rows.link_net_se];
    for j = 1:2
        H = entry.(fields{j});
        for u = 1:size(H,1)
            achieved = 0;
            for f = 1:size(H,3)
                powers = abs(H(u,:,f)*plan.directions(:,:,f)).^2.*plan.power.';
                cochannel = plan.groups==plan.groups(u);
                cochannel(u) = false;
                achieved = achieved+log2(1+powers(u)/(1+sum(powers(cochannel))));
            end
            assert(abs(expected(u,j)-achieved*plan.airtime(u)/size(H,3))<1e-10);
        end
    end
end
end
