function outDir=run_paper(mode,runDir)
% RUN_PAPER 用基础 MATLAB 复现这套闭环 ISAC 仿真。
%   run_paper('figures') 用已保存的 CSV 重新画图。
%   run_paper('multiuser') 比较多个用户同频传输时的净速率、中断和告警。
%   run_paper('training') 训练两个 RF 编码器，再用新场景测试闭环选束。
%   run_paper('quick') 用 10 个训练场景和 6 个测试场景跑一遍各阶段。
%   run_paper('full') 重跑主实验、风险项对照、双用户实验和 RF 实验。
%   可以用第二个参数指定输出目录。
root=fileparts(mfilename('fullpath'));addpath(fullfile(root,'matlab'));
if nargin<1
    if isfile(fullfile(root,'results','trials.csv'))
        mode='figures';
    else
        mode='multiuser';
    end
end
if ~any(strcmp(mode,{'figures','training','quick','full','multiuser'})),error('Use figures, training, quick, full or multiuser');end
if strcmp(mode,'figures')
    if nargin<2,runDir=fullfile(root,'runs','frozen_figures');end
    plot_isac_results(fullfile(root,'results'),runDir);outDir=runDir;return
end
if nargin<2
    if exist('OCTAVE_VERSION','builtin')
        stamp=strftime('%Y%m%d_%H%M%S',localtime(time()));
    else
        stamp=char(datetime('now','Format','yyyyMMdd_HHmmss'));
    end
    runDir=fullfile(root,'runs',[mode,'_',stamp]);
end
if strcmp(mode,'multiuser')
    run_multiuser(runDir);
    outDir=runDir;
    return
end
outDir=fullfile(runDir,'results');
if exist(outDir,'dir'),error('Output already exists: specify a new run directory.');end
if strcmp(mode,'training')
    run_isac_sim(outDir,128,128,'latent');
    run_isac_sim(outDir,[],128,'fresh_controls');summarize_fresh(outDir);
    plot_latent_results(outDir,fullfile(runDir,'figures'));
else
    if strcmp(mode,'full'),nTrain=128;nTest=192;nFresh=128;else,nTrain=10;nTest=6;nFresh=6;end
    run_isac_sim(outDir,nTrain,nTest);
    run_isac_sim(outDir,[],nTest,'risk');
    summarize_isac(outDir);summarize_risk(outDir);
    % quick 和 full 共用同一套双用户数据，都是 160 个场景。
    run_two_user(outDir,fullfile(root,'fixtures','two_user_scenes.csv'));
    run_isac_sim(outDir,nTrain,nFresh,'latent');
    run_isac_sim(outDir,[],nFresh,'fresh_controls');summarize_fresh(outDir);
    plot_isac_results(outDir,fullfile(runDir,'figures'));
end
fprintf('Numerical results: %s\n',outDir);
end
