function plot_isac_results(dataDir,outDir)
% PLOT_ISAC_RESULTS 从原始 CSV 画 5 张主图，有双用户数据时再画补图。
%   例如 plot_isac_results('results','figures/matlab_export')。
% 算百分位区间时按整条轨迹重采样，同一条轨迹上的各策略一起取。
% 需要 MATLAB 图形功能，或配置可用绘图工具包的 GNU Octave。
if nargin<1, dataDir=fullfile(fileparts(fileparts(mfilename('fullpath'))),'results'); end
if nargin<2, outDir=fullfile(fileparts(dataDir),'figures','matlab_export'); end
if ~exist(outDir,'dir'),mkdir(outDir);end
pol={'los','reflect','reactive','predict','learned','oracle'};
names={'Track LoS','Track reflection','Current geometry','Forecast geometry','Learned blockage','Full-CSI oracle'};
bands={'wide','cold20','switch'}; bnames={'100 MHz','20 MHz cold start','100 to 20 MHz'};
cols=[56 118 164;162 105 32;154 82 122;113 130 44;0 119 110;38 52 65]/255;
ls={':','--','-.','--','-','-.'};
T=loadcsv(fullfile(dataDir,'trials.csv'),'%f%f%f%s%s%f%f%f%f%f%f%f');
S=loadcsv(fullfile(dataDir,'scenes.csv'),repmat('%f',1,15));
for k=1:numel(T), if numel(T{k})~=numel(T{1}), error('Inconsistent trial row count');end,end
N=cellfun(@(p)sum(strcmp(T{5},p)),pol);
if any(N==0) || sum(N)~=numel(T{1}),error('Missing or unexpected policy rows.');end
scenes=unique(T{1}); cold=strcmp(T{4},'cold20'); pred=strcmp(T{5},'predict');
fractions=zeros(numel(scenes),1); fullEvent=false(size(fractions));
for k=1:numel(scenes)
    ix=find(cold & pred & T{1}==scenes(k));[~,ord]=sort(T{2}(ix));ix=ix(ord);
    b=T{7}(ix);fractions(k)=mean(b); rising=find(diff(b)==1);falling=find(diff(b)==-1);
    fullEvent(k)=~isempty(rising)&&~isempty(falling)&&rising(1)<falling(end);
end
pool=find(fullEvent);if isempty(pool),pool=1:numel(scenes);end
[~,j]=min(abs(fractions(pool)-median(fractions(pool)))); exemplar=scenes(pool(j));
which=find(cold & pred & T{1}==exemplar); scoredCpi=sort(T{2}(which));
g=find(S{1}==exemplar);[~,ord]=sort(S{2}(g));g=g(ord);included=g(ismember(S{2}(g),scoredCpi));
cand=included(S{14}(included)==1 & S{15}(included)==1);
if isempty(cand), cand=included(S{14}(included)==1);end
if isempty(cand), cand=included;end
r=cand(floor((numel(cand)-1)/2)+1);
fig=canvas(7.16,3.92);ax=axes('position',[.105 .23 .85 .64]);hold(ax,'on');
plot([S{10}(r),S{11}(r)],[S{9}(r),S{9}(r)],'-','Color',[.3 .36 .40],'LineWidth',3.6);
text(mean([S{10}(r),S{11}(r)]),S{9}(r)+.85,'Mapped wall segment','HorizontalAlignment','center');
style='-';if S{14}(r),style='--';end
h(1)=plot([0,S{4}(r)],[0,S{5}(r)],style,'Color',cols(1,:),'LineWidth',1.8);
style='-';if ~S{15}(r),style=':';end
h(2)=plot([0,S{12}(r),S{4}(r)],[0,S{13}(r),S{5}(r)],style,'Color',cols(2,:),'LineWidth',1.8);
h(3)=plot(S{4}(g),S{5}(g),':','Color',cols(5,:),'LineWidth',1.5);
h(4)=plot(S{6}(g),S{7}(g),':','Color',[.70 .35 .23],'LineWidth',1.5);
t=linspace(0,2*pi,80);patch(S{6}(r)+S{8}(r)*cos(t),S{7}(r)+S{8}(r)*sin(t),[.96 .88 .82],'EdgeColor',[.69 .34 .21]);
plot(0,0,'^','MarkerFaceColor',cols(6,:),'Color',cols(6,:),'MarkerSize',8);
plot(S{4}(r),S{5}(r),'o','MarkerFaceColor',cols(5,:),'Color',cols(5,:),'MarkerSize',6);
text(.4,-1.45,'Base station');text(S{4}(r)+.5,S{5}(r)-1.45,'Served user');
text(S{6}(r),S{7}(r)-S{8}(r)-.85,'Moving blocker','HorizontalAlignment','center');
axis equal;xlim([-3,max([S{4}(g);S{11}(g)])+7]);ylim([min([S{7}(g);S{5}(g);-2])-2,max([S{7}(g);S{9}(g)])+3.7]);grid on;box off;xlabel('Down-range position (m)');ylabel('Cross-range position (m)');
title(sprintf('Physical scene  |  episode %d, CPI %d',exemplar,S{2}(r)));
a=axes('Position',[.07 .03 .90 .07]);axis([0 4 0 1]);axis off;hold(a,'on');
legLabels={'Direct path','Specular candidate','User trajectory','Blocker trajectory'};
for j=1:4, x=j-1+.02;plot([x,x+.18],[.5,.5],'Color',get(h(j),'Color'),'LineStyle',get(h(j),'LineStyle'),'LineWidth',1.3);text(x+.21,.5,legLabels{j},'FontSize',7.0);end
save_isac_figure(fig,fullfile(outDir,'fig1_scene'));

fig=canvas(7.16,3.73);axes('Position',[.03 .04 .95 .94]);axis([0 12 0 6]);axis off;hold on
text(.15,5.72,'Causal sensing and beam control','FontWeight','bold','FontSize',13);
text(.15,5.30,'CPI k','Color',cols(5,:),'FontWeight','bold');
text(8.65,5.30,'CPI k + 1','Color',cols(5,:),'FontWeight','bold');
plot([8.24 8.24],[.43 5.27],':','Color',[.72 .78 .79]);
card(.15,3.46,2.32,1.42,'Transmit',{'Common reference +','selected data beam.'},true);
card(3.,3.46,2.28,1.42,'Measure echo',{'Array responses at','active frequencies.'},false);
card(5.77,3.46,2.12,1.42,'Track geometry',{'Estimate user and','blocker positions.'},false);
card(8.67,3.46,3.11,1.42,'Execute chosen beam',{'Deliver payload and measure','the next echo.'},true);
card(5.75,.92,2.17,1.74,'Score codebook',{'Estimate blockage.','Evaluate all beams.','Commit next action.'},true);
card(.15,.92,4.0,1.74,'Physical channel evaluator',{'True user, blocker and wall paths.','Measure achieved downlink efficiency.'},false);
arr(2.50,4.18,2.95,4.18);arr(5.31,4.18,5.72,4.18);arr(6.83,3.40,6.83,2.73);arr(1.38,3.40,1.38,2.73);
plot([7.93,10.16],[1.8,1.8],'-','Color',cols(5,:));arr(10.16,1.8,10.16,3.4);
text(8.40,2.07,'command','FontSize',7.8);text(1.55,3.02,'applied beam','FontSize',7.4);
text(.15,.37,'Common reference: 1/8 of the time budget. Directional data: 7/8. The data beam also illuminates the scene.','FontSize',7.2);
save_isac_figure(fig,fullfile(outDir,'fig2_control'));

fig=canvas(7.16,3.02); high=ceil(2*max(T{10}))/2;gx=linspace(0,high,151);
weights=bootweights(numel(scenes));
for b=1:3
    ax=subplot(1,3,b);hold on; B=strcmp(T{4},bands{b});
    for p=1:numel(pol)
        ix=find(B & strcmp(T{5},pol{p})); v=sort(T{10}(ix)); n=numel(v);
        if p==5
            cs=zeros(numel(scenes),numel(gx));
            for j=1:numel(scenes)
                y=T{10}(ix(T{1}(ix)==scenes(j)));cs(j,:)=mean(bsxfun(@le,y,gx),1);
            end
            ci=pct(weights*cs);
            % 阴影和 ECDF 区间用同一组横坐标。
            [xs,lower]=stairs(gx,ci(1,:)); [~,upper]=stairs(gx,ci(2,:));
            patch([xs(:);flipud(xs(:))],[lower(:);flipud(upper(:))],[.86 .94 .93],'EdgeColor','none','HandleVisibility','off');
        end
        stairs([0;v;high],[0;(1:n)'/n;1],ls{p},'Color',cols(p,:),'LineWidth',1.1+.4*(p==5));
    end
    grid on;box off;ylim([0 1]);xlim([0 high]);title(bnames{b},'FontSize',9.2);
    if b==1,ylabel('Empirical CDF');else,set(ax,'YTickLabel',{});end
    set(ax,'Position',[.075+.308*(b-1),.30,.27,.55]);if b==2,xlabel('Per-CPI net spectral efficiency (bit/s/Hz)');end
end
legendpanel(names,cols,ls);
save_isac_figure(fig,fullfile(outDir,'fig3_rate_cdf'));

fig=canvas(7.16,4.05);ax=axes('Position',[.12 .49 .85 .40]);hold on;ix0=cold&T{1}==exemplar;
ymax=max(T{10}(ix0))*1.04;yl=[0,max(.1,ymax)];shade(scoredCpi,T{7}(which),T{2}(which),yl);
for p=1:numel(pol)
    ix=find(ix0 & strcmp(T{5},pol{p}));[x,ord]=sort(T{2}(ix));y=T{10}(ix);
    plot(x,y(ord),ls{p},'Color',cols(p,:),'LineWidth',1.15+.40*(p==5));
end
xlim([min(scoredCpi)-.5,max(scoredCpi)+.5]);ylim(yl);ylabel('Net efficiency (bit/s/Hz)');
title(sprintf('20 MHz | episode %d | shading marks direct-path blockage',exemplar));grid on;box off;set(ax,'XTickLabel',{});
axes('Position',[.12 .24 .85 .20]);hold on;
yl=[min(T{9}(ix0))-.7,max(T{9}(ix0))+.7];shade(scoredCpi,T{7}(which),T{2}(which),yl);
for p=3:5
    ix=find(ix0 & strcmp(T{5},pol{p}));[x,ord]=sort(T{2}(ix));y=T{9}(ix); y=y(ord);
    stairs([x-.5; x(end)+.5],[y;y(end)],ls{p},'Color',cols(p,:),'LineWidth',1.25);
end
ylim(yl);xlim([min(scoredCpi)-.5 max(scoredCpi)+.5]);ylabel('Beam index');xlabel('CPI index');grid on;box off;
legendpanel(names,cols,ls);
save_isac_figure(fig,fullfile(outDir,'fig4_episode'));

edges=[0 .25 .5 .75 1];groups=ones(size(fractions));
for j=1:numel(fractions),groups(j)=find(fractions(j)<=edges,1);end
A=nan(5,numel(pol));delta=nan(5,1);limits=nan(2,5);counts=zeros(5,1);labels={'0','(0,25]','(25,50]','(50,75]','(75,100]'};
for k=1:5
    ids=scenes(groups==k);counts(k)=numel(ids);mat=nan(numel(ids),numel(pol));if isempty(ids),continue;end
    for j=1:numel(ids)
        for p=1:numel(pol),mat(j,p)=mean(T{10}(cold & T{1}==ids(j)&strcmp(T{5},pol{p})));end
    end
    A(k,:)=mean(mat,1);difference=mat(:,5)-mat(:,4);delta(k)=mean(difference);
    if numel(ids)>1, limits(:,k)=pct(bootweights(numel(ids))*difference);end
end
fig=canvas(7.16,4.27);ax=axes('Position',[.13 .49 .84 .41]);hold on;
for p=1:numel(pol),plot(1:5,A(:,p),ls{p},'Color',cols(p,:),'Marker','o','MarkerSize',3.3,'LineWidth',1.24);end
xlim([.6 5.4]);ylim([0,max(A(isfinite(A)))*1.08]);ylabel('Mean net efficiency (bit/s/Hz)');set(ax,'XTickLabel',{});grid on;box off;
title('20 MHz sensing | episode-level comparisons');
ax=axes('Position',[.13 .245 .84 .185]);hold on;plot([.6 5.4],[0 0],'-','Color',[.40 .47 .49],'LineWidth',.7);
for k=1:5
    if isfinite(delta(k)),plot(k,delta(k),'o','Color',cols(5,:),'MarkerFaceColor',cols(5,:));end
    if all(isfinite(limits(:,k))),plot([k k],limits(:,k),'-','Color',cols(5,:),'LineWidth',1.5);end
    labels{k}=sprintf('%s (n=%d)',labels{k},counts(k));
end
grid on;box off;xlim([.6 5.4]);set(ax,'XTick',1:5,'XTickLabel',labels,'FontSize',7.3);
ylabel('Learned - forecast');xlabel('Fraction of scored CPIs with blocked direct path (%)');
legendpanel(names,cols,ls);
save_isac_figure(fig,fullfile(outDir,'fig5_blockage_fraction'));
twoFile=fullfile(dataDir,'two_user.csv');
if exist(twoFile,'file'), two_user_figure(twoFile,outDir);end
if exist(fullfile(dataDir,'latent_trials.csv'),'file'),plot_latent_results(dataDir,outDir);end
end

function two_user_figure(file,outDir)
D=loadcsv(file,'%f%f%s%f%f%f%f%f%f');pol={'independent','joint','joint_risk','oracle_sum'};
names={'Independent beams','Joint sum rate','Joint with outage cost','Sum-rate oracle'};
colors=[82 103 115;101 126 46;0 119 110;38 52 65]/255;
units={'Mean sum SE (bit/s/Hz)','Outage probability (%)','5th percentile SE (bit/s/Hz)'};
titles={'(a) Sum rate','(b) User outage','(c) User lower tail'};
A=zeros(4,3);
for j=1:4
    ix=strcmp(D{3},pol{j}); if ~any(ix),error('Missing two-user policy %s',pol{j});end
    z=sort([D{6}(ix);D{7}(ix)]);pos=1+.05*(numel(z)-1);
    q=z(floor(pos))+(pos-floor(pos))*(z(ceil(pos))-z(floor(pos)));
    A(j,:)=[mean(D{6}(ix)+D{7}(ix)),100*mean(z<1.5),q];
end
fig=canvas(7.16,2.72);
for i=1:3
    ax=axes('Position',[.19+(i-1)*.275 .25 .237 .52]);hold(ax,'on');
    for j=1:4
        patch([0 A(j,i) A(j,i) 0],j+[-.27 -.27 .27 .27],colors(j,:),'EdgeColor','none');
        text(A(j,i)+.025*max(A(:,i)),j,sprintf('%.2f',A(j,i)),'FontSize',7.0);
    end
    ylim([.35 4.65]);xlim([0,1.33*max(A(:,i))]);set(ax,'YDir','reverse','YTick',1:4,'FontSize',7.4);
    if i==1,set(ax,'YTickLabel',names);else,set(ax,'YTickLabel',{});end
    xlabel(units{i},'FontSize',7.1);title(titles{i},'FontSize',8.8);box off;
end
axes('Position',[.19 .91 .8 .06]);axis off;text(0,.5,'Two-user precoding with one-CPI-old CSI','FontSize',10.2,'FontWeight','bold');
axes('Position',[.19 .05 .8 .06]);axis off;text(0,.4,'Only the sum-rate oracle uses the execution-time channel.','FontSize',7.6);
save_isac_figure(fig,fullfile(outDir,'figS1_two_user'));
end

function vals=loadcsv(path,fmt)
f=fopen(path,'r');if f<0,error('Cannot open %s',path);end
c=onCleanup(@() fclose(f));header=strsplit(strtrim(fgetl(f)),',');expected=numel(strfind(fmt,'%'));
if numel(header)<expected,error('Incomplete CSV header in %s',path);end
fmt=[fmt,repmat('%f',1,numel(header)-expected)];
vals=textscan(f,fmt,'Delimiter',',','ReturnOnError',false);
end
function fig=canvas(w,h)
fig=figure('Visible','off','Color','white','Units','inches','Position',[1 1 w h], ...
    'PaperUnits','inches','PaperPosition',[0 0 w h],'PaperSize',[w h], ...
    'DefaultAxesFontName','Helvetica','DefaultAxesFontSize',8,'DefaultTextFontName','Helvetica','DefaultTextFontSize',8);
end
function legendpanel(names,c,ls)
a=axes('Position',[.1 .004 .84 .11]);axis([0 3 0 2]);axis off;hold(a,'on');
for j=1:numel(names)
    x=mod(j-1,3)+.02;y=1.45-floor((j-1)/3)*.90;
    plot([x x+.15],[y y],ls{j},'Color',c(j,:),'LineWidth',1.6);
    text(x+.18,y,names{j},'FontSize',7.1,'VerticalAlignment','middle');
end
end
function card(x,y,w,h,title,lines,accent)
fill=[1 1 1];edge=[.76 .81 .83];if accent,fill=[.92 .96 .95];edge=[.52 .68 .65];end
rectangle('Position',[x y w h],'FaceColor',fill,'EdgeColor',edge);
text(x+.12,y+h-.18,title,'FontWeight','bold','VerticalAlignment','top','FontSize',8.5);
for j=1:numel(lines),text(x+.12,y+h-.60-.26*(j-1),lines{j},'VerticalAlignment','top','FontSize',7.0);end
end
function arr(x1,y1,x2,y2)
d=[x2-x1,y2-y1];d=d/norm(d);perp=[-d(2),d(1)];tip=[x2,y2];base=tip-.11*d;
plot([x1 x2],[y1 y2],'-','Color',[.32 .42 .46]);
xy=[tip; base+.055*perp; base-.055*perp];patch(xy(:,1),xy(:,2),[.32 .42 .46],'EdgeColor','none');
end
function W=bootweights(n)
B=1600;W=zeros(B,n);s=19437;modulus=2147483647;
for i=1:B
    for j=1:n
        s=mod(48271*s,modulus);idx=floor(s*n/modulus)+1;W(i,idx)=W(i,idx)+1/n;
    end
end
end
function q=pct(x)
x=sort(x,1);n=size(x,1);q=zeros(2,size(x,2));p=[.025,.975];
for k=1:2,pos=1+p(k)*(n-1);lo=floor(pos);hi=ceil(pos);q(k,:)=x(lo,:)+(pos-lo)*(x(hi,:)-x(lo,:));end
end
function shade(cpi,b,allCpi,limits)
for x=cpi(:)'
    k=find(allCpi==x,1);if b(k),patch(x+[-.5 .5 .5 -.5],[limits(1),limits(1),limits(2),limits(2)], ...
          [.965 .895 .843],'EdgeColor','none','HandleVisibility','off');end
end
end
