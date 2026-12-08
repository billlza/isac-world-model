function [models,stats] = fit_rf_latent(H,Tnext,Tnow,G,y,scene,coeff)
% FIT_RF_LATENT 对比预测下一帧 RF 表示和重建当前帧 RF 表示。
% H 拼接最近四个已完成的 CPI，每帧有 16 个融合功率值和实际发出的波束方向。
% Tnext 和 Tnow 都是由参考符号得到的 16 格功率图。
% G 沿用 fit_blockage 的 8 个几何特征，均在决策时可用。
% y 表示下一 CPI 是否遮挡。场景排序后，每隔五个留出一个完整场景。
% 控制器推理时调用 rf_blockage_prob(models.future,Hrow,Grow)。
y = y(:); scene = scene(:); coeff = coeff(:);
n = size(H,1);
if ~isequal(size(H),[n 68]) || ~isequal(size(Tnext),[n 16]) || ...
        ~isequal(size(Tnow),[n 16]) || ~isequal(size(G),[n 8]) || ...
        numel(y) ~= n || numel(scene) ~= n || numel(coeff) ~= 9
    error('fit_rf_latent:shape','Expected 68 history, 16 target and 8 geometry columns.');
end
if any(~isfinite([H(:); Tnext(:); Tnow(:); G(:); y; scene; coeff])) || ...
        any(y ~= 0 & y ~= 1)
    error('fit_rf_latent:values','Training inputs must be finite and labels binary.');
end
ids = unique(scene);
if numel(ids) < 5, error('fit_rf_latent:scenes','Need at least five distinct scenes.'); end
validation = ismember(scene,ids(5:5:end));
fit = ~validation;
if numel(unique(y(fit))) ~= 2
    error('fit_rf_latent:classes','The training subset must contain both classes.');
end
[historyCenter,historyScale] = center_scale(H(fit,:));
X = bsxfun(@rdivide,bsxfun(@minus,H,historyCenter),historyScale);

% 两个任务共用一组基，保证学习目标用的是同一个坐标系。
% 缩放参数和 SVD 都只用拟合场景的参考符号数据来算。
pooled = [Tnow(fit,:);Tnext(fit,:)];
[targetCenter,targetScale] = center_scale(pooled);
pooled = bsxfun(@rdivide,bsxfun(@minus,pooled,targetCenter),targetScale);
[~,~,vectors] = svd(pooled,'econ');
if size(vectors,2) < 8, error('fit_rf_latent:rank','Need at least eight fitting reference rows.'); end
basis = vectors(:,1:8);
for j = 1:size(basis,2)
    [~,i] = max(abs(basis(:,j)));
    if basis(i,j) < 0, basis(:,j) = -basis(:,j); end
end
models.target = struct('center',targetCenter,'scale',targetScale,'basis',basis);
settings = struct('width',24,'latent_dim',8,'steps',120,'learning_rate',0.006, ...
    'weight_decay',1e-4,'head_l2',0.01,'initialization_seed',190773);
initial = initialize_network(size(X,2),settings);
offset = coeff(1) + G*coeff(2:end);
geometryProb = 0.5*(1+tanh(offset/2));
stats.settings = settings;
stats.fit_scenes = numel(unique(scene(fit)));
stats.validation_scenes = numel(unique(scene(validation)));
stats.fit_rows = nnz(fit);
stats.validation_rows = nnz(validation);
stats.geometry_validation_brier = mean((geometryProb(validation)-y(validation)).^2);
stats.target_type = 'normalized 16-bin fixed-reference RF power maps, projected on one fit-only 8D PCA basis';
stats.history_order = 'oldest to latest, each 16 fused RF bins then one executed beam direction cosine';

names = {'future','current'};
targets = {Tnext,Tnow};
for j = 1:numel(names)
    target = bsxfun(@rdivide,bsxfun(@minus,targets{j},targetCenter),targetScale)*basis;
    [net,objective] = train_encoder(X(fit,:),target(fit,:),initial,settings);
    rep = encoder_output(X,net);
    [repCenter,repScale] = center_scale(rep(fit,:));
    Z = bsxfun(@rdivide,bsxfun(@minus,rep,repCenter),repScale);
    head = fit_residual_head(Z(fit,:),y(fit),offset(fit),settings.head_l2);
    model = struct('history_center',historyCenter,'history_scale',historyScale, ...
        'net',net,'rep_center',repCenter,'rep_scale',repScale,'head',head,'geometry_coeff',coeff);
    models.(names{j}) = model;
    p = rf_blockage_prob(model,H,G);
    initialRep = encoder_output(X,initial);
    targetMean = mean(target(fit,:),1);
    validationReference = bsxfun(@minus,target(validation,:),targetMean);
    metrics.fit_mse_initial = mse(initialRep(fit,:)-target(fit,:));
    metrics.validation_mse_initial = mse(initialRep(validation,:)-target(validation,:));
    metrics.fit_mse_final = mse(rep(fit,:)-target(fit,:));
    metrics.validation_mse_final = mse(rep(validation,:)-target(validation,:));
    metrics.validation_mse_fit_mean = mse(validationReference);
    metrics.fit_brier = mean((p(fit)-y(fit)).^2);
    metrics.validation_brier = mean((p(validation)-y(validation)).^2);
    metrics.final_pretrain_gradient_max = objective.gradient_max;
    stats.(names{j}) = metrics;
end
end

function [center,scale] = center_scale(X)
center = mean(X,1);
scale = std(X,1,1);
scale(scale < 1e-8) = 1;
end

function v = mse(residual)
v = mean(residual(:).^2);
end

function net = initialize_network(inputWidth,settings)
% 用固定的 Park–Miller 序列做 Glorot 均匀初始化，保留调用方的随机数状态。
width = settings.width; d = settings.latent_dim;
u = zeros(inputWidth*width + width*d,1);
state = settings.initialization_seed;
for i = 1:numel(u)
    state = mod(48271*state,2147483647);
    u(i) = 2*state/2147483647-1;
end
split = inputWidth*width;
net.W1 = reshape(u(1:split),inputWidth,width)*sqrt(6/(inputWidth+width));
net.b1 = zeros(1,width);
net.W2 = reshape(u(split+1:end),width,d)*sqrt(6/(width+d));
net.b2 = zeros(1,d);
end

function [out,hidden] = encoder_output(X,net)
hidden = tanh(bsxfun(@plus,X*net.W1,net.b1));
out = bsxfun(@plus,hidden*net.W2,net.b2);
end

function [gradient,maxnorm] = encoder_gradient(X,target,net,decay)
[pred,hidden] = encoder_output(X,net);
% 目标函数是均方误差的一半加上 L2 惩罚的一半。
delta = (pred-target)/numel(target);
gradient.W2 = hidden.'*delta + decay*net.W2;
gradient.b2 = sum(delta,1);
hiddenDelta = (delta*net.W2.').*(1-hidden.^2);
gradient.W1 = X.'*hiddenDelta + decay*net.W1;
gradient.b1 = sum(hiddenDelta,1);
maxnorm = max(abs([gradient.W1(:);gradient.b1(:);gradient.W2(:);gradient.b2(:)]));
end

function [net,diagnostics] = train_encoder(X,target,net,settings)
% 两个任务从同一组初始权重出发，使用相同的全批量 Adam 更新设置。
names = fieldnames(net);
for j = 1:numel(names)
    first.(names{j}) = zeros(size(net.(names{j})));
end
second = first;
for step = 1:settings.steps
    g = encoder_gradient(X,target,net,settings.weight_decay);
    for j = 1:numel(names)
        key = names{j};
        first.(key) = 0.9*first.(key) + 0.1*g.(key);
        second.(key) = 0.999*second.(key) + 0.001*g.(key).^2;
        mhat = first.(key)/(1-0.9^step);
        vhat = second.(key)/(1-0.999^step);
        net.(key) = net.(key) - settings.learning_rate*mhat./(sqrt(vhat)+1e-8);
    end
end
[~,diagnostics.gradient_max] = encoder_gradient(X,target,net,settings.weight_decay);
end

function theta = fit_residual_head(Z,y,offset,lambda)
% 把几何模型的 logit 固定为偏置项，RF 编码器也先冻结。
% 这一步只拟合一个截距和 8 个 RF 特征系数。
A = [ones(size(Z,1),1),Z];
n = size(A,1);
theta = zeros(size(A,2),1);
penalty = diag([0,ones(1,size(Z,2))]);
for iteration = 1:80
    p = 0.5*(1+tanh((offset+A*theta)/2));
    g = A.'*(p-y)/n + lambda*penalty*theta;
    if norm(g,inf) < 1e-9, return; end
    Hessian = A.'*bsxfun(@times,A,p.*(1-p))/n + lambda*penalty;
    direction = Hessian\g;
    initial = head_loss(A,y,offset,theta,lambda);
    step = 1;
    while head_loss(A,y,offset,theta-step*direction,lambda) > initial-1e-4*step*(g.'*direction)
        step = step/2;
        if step < 1e-10, error('fit_rf_latent:lineSearch','Residual-head line search failed.'); end
    end
    theta = theta-step*direction;
end
error('fit_rf_latent:convergence','Residual-head solver failed to converge.');
end

function value = head_loss(A,y,offset,theta,lambda)
z = offset+A*theta;
value = mean(max(z,0)+log1p(exp(-abs(z)))-y.*z) + 0.5*lambda*sum(theta(2:end).^2);
end
