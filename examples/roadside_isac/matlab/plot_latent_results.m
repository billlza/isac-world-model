function plot_latent_results(dataDir,outDir)
% PLOT_LATENT_RESULTS 用留出场景的逐帧结果画 RF 训练目标对照图。
%   例如 plot_latent_results('results','runs/latent_figures')。
% 算置信区间时按整个测试场景重采样，各策略用同一批场景。
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,dataDir=fullfile(root,'results');end
if nargin<2,outDir=fullfile(root,'runs','latent_figures');end
if ~exist(outDir,'dir'),mkdir(outDir);end
file=fullfile(dataDir,'latent_trials.csv');f=fopen(file,'r');
if f<0,error('Cannot open %s',file);end
cleanup=onCleanup(@() fclose(f));
header=strsplit(strtrim(fgetl(f)),','); keys={'scene','cpi','band','policy','se','outage'};
fmt=repmat({'%*s'},1,numel(header));
for j=1:numel(keys)
    pos=find(strcmp(header,keys{j}));if numel(pos)~=1,error('Missing column: %s',keys{j});end
    if j==3 || j==4,fmt{pos}='%s';else,fmt{pos}='%f';end
end
raw=textscan(f,[fmt{:}],'Delimiter',',','ReturnOnError',false);
kept=header(~strcmp(fmt,'%*s'));
for j=1:numel(keys),D.(keys{j})=raw{strcmp(keys{j},kept)};end
pol={'learned','latent_current','latent_future'};
bands={'wide','cold20','switch'}; labels={'100 MHz','20 MHz cold start','100 to 20 MHz'};
ids=unique(D.scene(ismember(D.band,bands)&ismember(D.policy,pol)));
n=numel(ids);if n<2,error('At least two independent test scenes required.');end
W=whole_scene_draws(n);scores=zeros(n,3,3,2);total=zeros(3,1);frames=[];
for b=1:3
    for p=1:3
        ix=strcmp(D.band,bands{b})&strcmp(D.policy,pol{p});dc=[D.scene(ix) D.cpi(ix)];
        [dc,ord]=sortrows(dc,[1,2]);se=D.se(ix);o=D.outage(ix);
        if isempty(frames),frames=dc;end
        if ~isequal(dc,frames)||size(unique(dc,'rows'),1)~=size(dc,1)
            error('All conditions must share unique scene-CPI pairs.');
        end
        if any(~isfinite(se))||any(~ismember(o,[0,1])),error('Invalid SE or outage values.');end
        [~,sid]=ismember(dc(:,1),ids);
        scores(:,b,p,1)=accumarray(sid,se(ord),[n 1],@mean);
        scores(:,b,p,2)=100*accumarray(sid,o(ord),[n 1],@mean);
    end
    total(b)=size(frames,1);
end
absFile=fopen(fullfile(outDir,'latent_policy_summary.csv'),'w');
if absFile<0,error('Cannot write policy summary.');end
absCleanup=onCleanup(@()fclose(absFile));
fprintf(absFile,'band,policy,episodes,scored_scene_cpis,mean_net_se,mean_outage_pct\n');
pointsFile=fopen(fullfile(outDir,'figS2_points.csv'),'w');
if pointsFile<0,error('Cannot write paired summaries.');end
pointCleanup=onCleanup(@()fclose(pointsFile));
fprintf(pointsFile,'band,policy,reference,metric,episodes,scored_scene_cpis,paired_mean_change,lower95,upper95\n');
metrics={'se','outage_pct'};contrasts=[1 1;1 2;1 3;2 3];est=zeros(3,2,2);ci=zeros(3,2,2,2);
for b=1:3
    for p=1:3
        fprintf(absFile,'%s,%s,%d,%d,%.15g,%.15g\n',bands{b},pol{p},n,total(b),mean(scores(:,b,p,1)),mean(scores(:,b,p,2)));
    end
    for k=1:size(contrasts,1)
        r=contrasts(k,1);p=contrasts(k,2);
        for m=1:2
            diff=scores(:,b,p,m)-scores(:,b,r,m);avg=mean(diff);draw=sort(W*diff);
            bounds=zeros(2,1);prob=[.025 .975];
            for q=1:2
                at=1+prob(q)*(numel(draw)-1);lo=floor(at);hi=ceil(at);
                bounds(q)=draw(lo)+(at-lo)*(draw(hi)-draw(lo));
            end
            fprintf(pointsFile,'%s,%s,%s,%s,%d,%d,%.15g,%.15g,%.15g\n',bands{b},pol{p},pol{r},metrics{m},n,total(b),avg,bounds(1),bounds(2));
            if r==1 && p>1,est(b,p-1,m)=avg;ci(b,p-1,m,:)=reshape(bounds,1,1,1,2);end
        end
    end
end
fig=figure('Visible','off','Color','white','Units','inches','Position',[1 1 7.16 3.09], ...
  'PaperUnits','inches','PaperPosition',[0 0 7.16 3.09],'PaperSize',[7.16 3.09], ...
  'DefaultAxesFontName','Helvetica','DefaultTextFontName','Helvetica');
color=[150 97 39;0 119 110]/255; marks={'s','o'};off=[-.115 .115];
titles={'(a) Net spectral efficiency','(b) User outage'};
units={'Change (bit/s/Hz)','Change (percentage points)'};
for m=1:2
    ax=axes('Position',[.185+.421*(m-1),.32,.37,.46]);hold on;
    vals=[0;reshape(ci(:,:,m,:),[],1)];pad=.12*max(max(vals)-min(vals),.001);
    xlim([min(vals)-pad,max(vals)+pad]);ylim([.5 3.49]);set(ax,'YDir','reverse','YTick',1:3,'FontSize',7.5);
    if m==1,set(ax,'YTickLabel',labels);else,set(ax,'YTickLabel',{});end
    plot([0 0],[.5 3.49],'--','Color',[.45 .48 .49],'LineWidth',1);bounds=xlim;
    for y=[1.5 2.5],plot(bounds,[y y],'-','Color',[.81 .85 .86],'LineWidth',.55);end
    for b=1:3
        for p=1:2
            y=b+off(p);ends=reshape(ci(b,p,m,:),1,2);c=color(p,:);
            plot(ends,[y y],'-','Color',c,'LineWidth',1.6);
            for x=ends,plot([x x],y+[-.047 .047],'-','Color',c,'LineWidth',1);end
            plot(est(b,p,m),y,marks{p},'Color',c,'MarkerFaceColor',c,'MarkerSize',4.7);
        end
    end
    xlabel(units{m},'FontSize',8.0);title(titles{m},'FontSize',9.2);box off;
end
axes('Position',[.185 .90 .81 .095]);axis([0 1 0 1]);axis off;
text(0,.5,'Change from the geometry blockage head','FontSize',10.5,'FontWeight','bold');
axes('Position',[.19 .09 .79 .10]);axis([0 1 0 1]);axis off;hold on;
names={'Current-frame reconstruction','Next-frame prediction'};
for p=1:2
    x=.02+.52*(p-1);plot([x x+.05],[.6 .6],'-','Color',color(p,:),'LineWidth',1.3);
    plot(x+.025,.6,marks{p},'Color',color(p,:),'MarkerFaceColor',color(p,:),'MarkerSize',4.0);
    text(x+.063,.6,names{p},'FontSize',7.4);
end
axes('Position',[.185 .015 .81 .07]);axis([0 1 0 1]);axis off;
text(0,.6,sprintf('%d paired test scenes  |  95%% pointwise scene-bootstrap intervals',n),'FontSize',7.1);
stem=fullfile(outDir,'figS2_latent_transfer');
save_isac_figure(fig,stem);
end

function weights=whole_scene_draws(n)
% 沿用 Python 参考实现的抽样结果，各项对照用同一组抽样。
B=1600;state=19437;modulus=2147483647;weights=zeros(B,n);
for i=1:B
    for j=1:n
        state=mod(48271*state,modulus);id=floor(n*state/modulus)+1;weights(i,id)=weights(i,id)+1/n;
    end
end
end
