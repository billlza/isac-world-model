function summary = summarize_multiuser(trials,cfg,methods,outDir)
% 先在每条独立轨迹上算完指标，再在同一条轨迹上比较策略。弱用户和停发用户都计入。
counts = cfg.userCounts(:);
labels = {'users','method_index','scenes','decisions','mean_delivered_sum_se','outage_pct', ...
    'pooled_user_p05_se','mean_slot_min_se','mean_link_sum_se','link_outage_pct','alarm_pct', ...
    'false_positive_pct','false_negative_pct','p95_decision_ms','max_decision_ms','late_decisions', ...
    'missing_or_stale_pct','pilot_fraction','rescued_predictions','spoiled_predictions','on_time_grant_pct','mean_scene_worst_user_se'};
stats = zeros(numel(counts)*numel(methods),numel(labels));
effects = zeros(numel(counts)*(numel(methods)-1),9);
stream = RandStream('mt19937ar','Seed',7218);
draws = randi(stream,cfg.sceneCount,cfg.sceneCount,2000);
row = 0;
contrast = 0;
for i = 1:numel(counts)
    n = counts(i);
    scenes = zeros(cfg.sceneCount,2,numel(methods));
    for m = 1:numel(methods)
        t = trials(trials.users==n & trials.method_index==m,:);
        % 每种方法按场景、帧、用户落盘。先核对行序，再按同一帧汇总。
        assert(isequal(t.user_id,repmat((1:n)',cfg.sceneCount*cfg.steps,1)));
        frames = t(t.user_id==1,:);
        assert(isequal(frames.cpi,repmat((1:cfg.steps)',cfg.sceneCount,1)) && ...
            isequal(frames.scene,repelem((1:cfg.sceneCount)',cfg.steps)));
        rates = reshape(t.delivered_net_se,n,[]);
        outage = reshape(t.outage,n,[]);
        frameSum = sum(rates,1);
        frameOut = 100*mean(outage,1);
        scenes(:,1,m) = mean(reshape(frameSum,cfg.steps,[]),1).';
        scenes(:,2,m) = mean(reshape(frameOut,cfg.steps,[]),1).';
        linkOut = t.link_net_se<cfg.floor_se;
        userByScene = reshape(mean(reshape(rates,n,cfg.steps,cfg.sceneCount),2),n,cfg.sceneCount);
        row = row+1;
        stats(row,:) = [n,m,cfg.sceneCount,height(frames),mean(frameSum),mean(frameOut), ...
            quantile(t.delivered_net_se,.05),mean(min(rates,[],1)),n*mean(t.link_net_se), ...
            100*mean(linkOut),100*mean(t.alert),100*mean(t.alert(~linkOut)),100*mean(~t.alert(linkOut)), ...
            quantile(frames.decision_ms,.95),max(frames.decision_ms),sum(frames.late), ...
            100*mean(~t.usable_csi),n/cfg.resource_units,sum(t.alert_before & ~t.alert),sum(~t.alert_before & t.alert), ...
            100*mean(t.group_id>0 & ~t.late),mean(min(userByScene,[],1))];
    end
    target = find(methods=="service_scheduler");
    for m = setdiff(1:numel(methods),target)
        d = scenes(:,:,target)-scenes(:,:,m);
        a = d(:,1); b = d(:,2);
        ciA = quantile(mean(a(draws),1),[.025 .975]);
        ciB = quantile(mean(b(draws),1),[.025 .975]);
        contrast = contrast+1;
        effects(contrast,:) = [n,target,m,mean(a),ciA,mean(b),ciB];
    end
end
summary = array2table(stats,'VariableNames',labels);
summary.method = reshape(methods(summary.method_index),[],1);
writetable(summary,fullfile(outDir,'summary.csv'));
delta = array2table(effects,'VariableNames',{'users','target_index','reference_index','sum_se_delta', ...
    'sum_lo95','sum_hi95','outage_delta_pp','outage_lo95','outage_hi95'});
delta.target = reshape(methods(delta.target_index),[],1);
delta.reference = reshape(methods(delta.reference_index),[],1);
writetable(delta,fullfile(outDir,'paired_effects.csv'));

fig = figure('Visible','off','Color','w','Units','inches','Position',[1 1 8.4 4.4], ...
    'PaperUnits','inches','PaperSize',[8.4 4.4],'PaperPosition',[0 0 8.4 4.4]);
layout = tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
titles = {'Total delivered spectral efficiency','Users below the service floor'};
fields = {'mean_delivered_sum_se','outage_pct'};
units = {'Sum net spectral efficiency (bit/s/Hz)','User outage (%)'};
colors = [.29 .43 .55;.64 .42 .16;.41 .47 .33;.59 .45 .62;.10 .39 .69;.26 .67 .74;.54 .33 .12;.00 .45 .39;.63 .21 .12];
styles = {':o','--s','-.^',':d','--x',':+','-.v','-o','-s'};
for j = 1:2
    ax = nexttile(layout);
    hold(ax,'on');
    for m = 1:numel(methods)
        rows = sortrows(summary(summary.method_index==m,:),'users');
        plot(ax,rows.users,rows.(fields{j}),styles{m},'Color',colors(m,:), ...
            'LineWidth',1.4,'MarkerSize',5);
    end
    title(ax,titles{j},'FontSize',10);
    xlabel(ax,'Users sharing the block'); ylabel(ax,units{j}); grid(ax,'on');
    xticks(ax,sort(counts)); xlim(ax,[min(counts)-.25 max(counts)+.25]);
end
legendLabels = {'Independent beams','Joint analog + risk','Equal-airtime TDMA', ...
    'Hybrid MRT','Hybrid RZF','RZF + alarm control','Wideband SLNR','Grouped SLNR','Across-frame scheduler'};
lg = legend(ax,legendLabels,'NumColumns',3);
lg.Layout.Tile = 'south';
stem = fullfile(outDir,'multiuser_performance');
savefig(fig,[stem,'.fig']);
save_isac_figure(fig,stem);
end
