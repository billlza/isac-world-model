function test_rf_latent(outputFile)
% TEST_RF_LATENT 检查训练、几何模型冻结、批量推理和训练数据隔离。
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'matlab'));
saved = rng;
cleanup = onCleanup(@() rng(saved));
rng(42819,'twister');
n = 240;
scenes = repelem((1:20)',12);
H = randn(n,68);
G = randn(n,8);
current = tanh(H(:,1:8))*randn(8,16) + .04*randn(n,16);
future = tanh(.72*H(:,9:16)+.28*H(:,1:8))*randn(8,16) + .04*randn(n,16);
coeff = [-.2;.1*randn(8,1)];
y = rand(n,1) < 1./(1+exp(-coeff(1)-G*coeff(2:end)-H(:,9)));
val = mod(scenes,5)==0;
[models,stats] = fit_rf_latent(H,future,current,G,y,scenes,coeff);
assert(stats.fit_scenes==16 && stats.validation_scenes==4);
names = {'future','current'};
for k = 1:numel(names)
    s = stats.(names{k});
    assert(s.fit_mse_final < 0.2*s.fit_mse_initial);
    assert(s.validation_mse_final < s.validation_mse_initial);
    model = models.(names{k});
    assert(isequal(model.geometry_coeff,coeff));
    p = rf_blockage_prob(model,H,G);
    assert(all(isfinite(p) & p >= 0 & p <= 1));
    assert(abs(mean((p(val)-y(val)).^2)-s.validation_brier) < 1e-12);
    assert(abs(p(15)-rf_blockage_prob(model,H(15,:),G(15,:))) < 1e-12);
end
% 改动所有留出数据，检查拟合得到的统计量和权重是否完全一致。
H(val,:) = -123*H(val,:);
G(val,:) = 37+G(val,:);
current(val,:) = 33-current(val,:);
future(val,:) = 28*future(val,:);
y(val) = 1-y(val);
[changed,~] = fit_rf_latent(H,future,current,G,y,scenes,coeff);
assert(isequal(models,changed));
if nargin>0
    report = struct('fixture','240 synthetic rows, 20 disjoint scenes, held-out perturbation', ...
        'runtime',version,'frozen_geometry_verified',true,'single_vs_batch_within',1e-12, ...
        'bitwise_invariance_to_heldout_labels_features_targets',true,'fit',stats);
    fid = fopen(outputFile,'w');
    if fid < 0, error('Cannot open %s',outputFile); end
    closer = onCleanup(@() fclose(fid));
    fprintf(fid,'%s\n',jsonencode(report));
end
end
