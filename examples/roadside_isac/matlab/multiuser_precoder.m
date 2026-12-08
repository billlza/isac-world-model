function plan = multiuser_precoder(method,H,codebook,payloadFraction,floorSE,penalty,switchFraction,mustServe)
% 控制器只收已经到达的信道估计。H 的三维依次对应用户、发射天线和子带。
% 返回每个子带的波束方向和各用户的功率份额，供发射端和独立评分端使用。
[n,antennas,tones] = size(H);
if nargin<8, mustServe = false(n,1); end
assert(islogical(mustServe) && isequal(size(mustServe),[n 1]));
assert(n>=1 && n<=antennas && size(codebook,1)==antennas && all(isfinite(H(:))), ...
    'ISAC:CSI','请传入可用用户的有限信道估计。');
assert(all(isfinite(codebook(:))) && all(abs(sum(abs(codebook).^2,1)-1)<1e-9), ...
    'ISAC:Codebook','每个候选波束都需要单位范数。');
assert(isscalar(payloadFraction) && payloadFraction<=1 && switchFraction>=0 && ...
    payloadFraction>(n-1)*switchFraction && floorSE>=0 && penalty>=0, ...
    'ISAC:Budget','门限、风险权重或时频资源设置无效。');
if any(strcmp(method,{'wide_slnr','grouped_slnr','service_scheduler'}))
    covariance = user_covariance(H);
    plan = leakage_schedule(method,H,covariance,codebook,payloadFraction,floorSE,penalty,switchFraction);
    if strcmp(method,'service_scheduler') && n>2 && any(plan.expected<floorSE)
        plan = schedule_streams(plan,H,covariance,codebook,payloadFraction,floorSE,penalty,mustServe);
    end
    return
end
plan.groups = ones(n,1);
plan.airtime = repmat(payloadFraction,n,1);
plan.power = ones(n,1)/n;
if any(strcmp(method,{'independent','joint_risk','tdma'}))
    gain = abs(pagemtimes(H,codebook)).^2;
    [~,beams] = max(mean(log2(1+gain/n),3),[],2);
    if strcmp(method,'joint_risk')
        beams = joint_analog(gain,beams,payloadFraction,floorSE,penalty);
    elseif strcmp(method,'tdma')
        plan.groups = (1:n)';
        plan.airtime(:) = (payloadFraction-(n-1)*switchFraction)/n;
        [~,beams] = max(mean(log2(1+gain),3),[],2);
        plan.power = ones(n,1);
    end
    directions = repmat(codebook(:,beams),1,1,tones);
else
    if ~any(strcmp(method,{'hybrid_mrt','hybrid_rzf','alarm_rzf'}))
        error('ISAC:Policy','未知的多用户策略 %s。',method);
    end
    [basis,beams] = rf_subspace(H,codebook);
    effective = pagemtimes(H,basis);
    adjoint = pagectranspose(effective);
    if strcmp(method,'hybrid_mrt')
        digital = adjoint;
    else
        % 总功率和接收噪声功率均归一化为 1，均分功率时正则项取用户数。
        gram = pagemtimes(effective,adjoint) + n*eye(n);
        digital = pagectranspose(pagemldivide(gram,effective));
    end
    directions = pagemtimes(basis,digital);
    norms = sqrt(sum(abs(directions).^2,1));
    norms(norms==0) = 1; % 某个频点没有可用增益时，该列保持零发射。
    directions = directions./norms;
end
gain = abs(pagemtimes(H,directions)).^2;
plan.initial = multiuser_rates(gain,plan.power,plan.airtime,plan.groups);
plan.expected = plan.initial;
if strcmp(method,'alarm_rzf') && n>1 && any(plan.initial<floorSE)
    [plan.power,plan.expected] = protect_service(gain,plan.power,plan.initial,payloadFraction,floorSE,penalty);
end
plan.directions = directions;
plan.rfBeams = beams(:);
end

function [basis,beams] = rf_subspace(H,codebook)
% 每次选一根码本束，尽量多保留所有用户在剩余空间里的宽带信道能量。
% 正交基只用于计算。实际预编码仍在所选恒模射频束张成的空间内。
[n,m,~] = size(H);
rows = reshape(permute(H,[1,3,2]),[],m);
covariance = rows'*rows;
basis = zeros(m,0);
beams = zeros(n,1);
for k = 1:n
    residual = codebook - basis*(basis'*codebook);
    energy = sum(abs(residual).^2,1);
    usable = energy>1e-12;
    if ~any(usable), error('ISAC:Rank','射频码本无法提供所需的独立空间方向。'); end
    score = -inf(size(energy));
    v = residual(:,usable);
    score(usable) = real(sum(conj(v).*(covariance*v),1))./energy(usable);
    [~,beams(k)] = max(score);
    [basis,~] = qr(codebook(:,beams(1:k)),0);
end
end

function beams = joint_analog(gain,beams,payload,floorSE,penalty)
% 双用户能把所有束对算完。更多用户从独立选束起步，每次更换一根束，最多扫三轮。
n = size(gain,1);
g = gain/n;
if n==2
    a = permute(g(1,:,:),[2,1,3]);
    b = permute(g(2,:,:),[2,1,3]);
    r1 = payload*mean(log2(1+a./(1+permute(a,[2,1,3]))),3);
    r2 = payload*mean(log2(1+permute(b,[2,1,3])./(1+b)),3);
    score = r1+r2-penalty*(double(r1<floorSE)+double(r2<floorSE));
    [~,ix] = max(score(:));
    [beams(1),beams(2)] = ind2sub(size(score),ix);
    return
end
toneCount = size(g,3);
for sweep = 1:3
    start = beams;
    for j = 1:n
        selected = g(:,beams,:);
        pages = reshape(selected,n*n,toneCount);
        desired = reshape(pages(1:n+1:end,:),n,1,toneCount);
        candidate = repmat(desired,1,size(g,2),1);
        candidate(j,:,:) = g(j,:,:);
        total = 1+sum(selected,2)-selected(:,j,:)+g;
        rates = payload*mean(log2(1+candidate./(total-candidate)),3);
        score = sum(rates-penalty*(rates<floorSE),1);
        [best,ix] = max(score);
        if best > score(beams(j))+1e-12, beams(j) = ix; end
    end
    if isequal(start,beams), break; end
end
end

function [bestPower,bestRates] = protect_service(gain,power,rates,payload,floorSE,penalty)
% 均分功率下有人预计达不到门限时，用干扰与直达增益估计一组均衡功率。
% 再用逐子带的净效率给九组候选打分。门限和总功率对所有候选都相同。
average = mean(gain,3);
diagonal = diag(average);
bestPower = power;
bestRates = rates;
if any(diagonal<=0), return; end
cross = average-diag(diagonal);
balanced = power;
for k = 1:16
    demand = (1+cross*balanced)./diagonal;
    balanced = demand/sum(demand);
end
bestScore = sum(rates)-penalty*sum(rates<floorSE);
for mix = (1:8)/8
    candidate = (1-mix)*power + mix*balanced;
    r = multiuser_rates(gain,candidate,payload,ones(size(candidate)));
    score = sum(r)-penalty*sum(r<floorSE);
    if score > bestScore+1e-12
        bestPower = candidate;
        bestRates = r;
        bestScore = score;
    end
end
end

function covariance = user_covariance(H)
% 用同一份已到达的宽带观测算用户的空间协方差，减少决策对单个子带瞬时相位的依赖。
[n,m,f] = size(H);
covariance = complex(zeros(m,m,n));
for u = 1:n
    rows = reshape(permute(H(u,:,:),[3,2,1]),f,m);
    covariance(:,:,u) = (rows'*rows)/f;
end
end

function plan = leakage_schedule(method,H,covariance,codebook,payload,floorSE,penalty,switchFraction)
[n,m,~] = size(H);
plan = leakage_groups(H,covariance,codebook,ones(n,1),payload,floorSE,penalty,switchFraction);
if strcmp(method,'wide_slnr') || n<4 || all(plan.expected>=floorSE), return; end
initial = plan.initial;
best = sum(plan.expected)-penalty*sum(plan.expected<floorSE);
vectors = reshape(covariance,m*m,n);
lengths = sqrt(sum(abs(vectors).^2,1));
similarity = real(vectors'*vectors)./max(lengths.'*lengths,eps);
[~,order] = sort(sum(similarity,2),'descend');
for groupCount = [2 4]
    if 2*groupCount>n, break; end
    % 优先处理与其他人最相似的用户。各组人数尽量接近，同组的空间重叠尽量小。
    groups = zeros(n,1);
    occupancy = zeros(groupCount,1);
    for u = order.'
        options = find(occupancy==min(occupancy));
        cost = zeros(size(options));
        for j = 1:numel(options)
            cost(j) = sum(similarity(u,groups==options(j)));
        end
        [~,j] = min(cost);
        groups(u) = options(j);
        occupancy(options(j)) = occupancy(options(j))+1;
    end
    candidate = leakage_groups(H,covariance,codebook,groups,payload,floorSE,penalty,switchFraction);
    score = sum(candidate.expected)-penalty*sum(candidate.expected<floorSE);
    if score>best+1e-12
        best = score;
        plan = candidate;
    end
end
plan.initial = initial;
end

function plan = leakage_groups(H,covariance,codebook,groups,payload,floorSE,penalty,switchFraction)
[n,m,f] = size(H);
count = max(groups);
net = payload-(count-1)*switchFraction;
plan.groups = groups;
plan.airtime = zeros(n,1);
plan.power = zeros(n,1);
plan.directions = complex(zeros(m,n,f));
plan.rfBeams = zeros(n,1);
plan.initial = zeros(n,1);
plan.expected = zeros(n,1);
for g = 1:count
    users = find(groups==g);
    streams = numel(users);
    share = net*streams/n;
    [q,rf] = rf_subspace(H(users,:,:),codebook);
    total = sum(covariance(:,:,users),3);
    directions = complex(zeros(m,streams));
    for j = 1:streams
        own = covariance(:,:,users(j));
        leakage = q'*(total-own)*q + streams*eye(streams);
        L = chol((leakage+leakage')/2,'lower');
        whitened = L\(q'*own*q)/L';
        [v,d] = eig((whitened+whitened')/2,'vector');
        [~,lead] = max(real(d));
        w = q*(L'\v(:,lead));
        directions(:,j) = w/norm(w);
    end
    gain = abs(pagemtimes(H(users,:,:),directions)).^2;
    power = ones(streams,1)/streams;
    rates = multiuser_rates(gain,power,share,ones(streams,1));
    plan.initial(users) = rates;
    if streams>1 && any(rates<floorSE)
        [power,rates] = protect_service(gain,power,rates,share,floorSE,penalty);
    end
    plan.expected(users) = rates;
    plan.airtime(users) = share;
    plan.power(users) = power;
    plan.rfBeams(users) = rf;
    plan.directions(:,users,:) = repmat(directions,1,1,f);
end
end

function plan = schedule_streams(plan,H,covariance,codebook,payload,floorSE,penalty,mustServe)
% 若全员在本帧传输仍有人达不到门限，尝试只给一组用户分配本帧，其余用户本帧速率计零。
% 每个用户依次作候选起点，再加入功率足、空间重叠小的用户；连续被推迟两次的人必须入选。
[n,m,f] = size(H);
limit = min(4,n-1);
if nnz(mustServe)>limit, return; end
vectors = reshape(covariance,m*m,n);
lengths = sqrt(sum(abs(vectors).^2,1));
overlap = real(vectors'*vectors)./max(lengths.'*lengths,eps);
strength = real(sum(vectors(1:m+1:end,:),1)).';
sets = false(n*limit,n);
count = 0;
for anchor = 1:n
    selected = mustServe;
    selected(anchor) = true;
    while nnz(selected)<=limit
        if nnz(selected)>=2
            count = count+1;
            sets(count,:) = selected.';
        end
        if nnz(selected)==limit, break; end
        marginal = strength.*(1-max(overlap(:,selected),[],2));
        marginal(selected) = -inf;
        [~,j] = max(marginal);
        selected(j) = true;
    end
end
sets = unique(sets(1:count,:),'rows','stable');
best = sum(plan.expected)-penalty*sum(plan.expected<floorSE);
initial = plan.initial;
for k = 1:size(sets,1)
    ids = find(sets(k,:));
    candidate = leakage_groups(H(ids,:,:),covariance(:,:,ids),codebook, ...
        ones(numel(ids),1),payload,floorSE,penalty,0);
    rate = zeros(n,1);
    rate(ids) = candidate.expected;
    utility = sum(rate)-penalty*sum(rate<floorSE);
    if utility<=best+1e-12, continue; end
    best = utility;
    plan.expected = rate;
    plan.groups = zeros(n,1); plan.groups(ids) = 1;
    plan.power = zeros(n,1); plan.power(ids) = candidate.power;
    plan.rfBeams = zeros(n,1); plan.rfBeams(ids) = candidate.rfBeams;
    plan.airtime = zeros(n,1); plan.airtime(ids) = payload;
    plan.directions = complex(zeros(m,n,f)); plan.directions(:,ids,:) = candidate.directions;
end
plan.initial = initial;
end
