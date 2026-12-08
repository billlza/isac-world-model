function summarize_isac(folder)
% SUMMARIZE_ISAC 汇总执行时的指标，重采样以整个测试场景为单位。
fid=fopen(fullfile(folder,'trials.csv'),'r');if fid<0,error('No trials.csv');end
closeIn=onCleanup(@()fclose(fid)); headers=strsplit(strtrim(fgetl(fid)),',');
fmt=repmat({'%f'},size(headers));
for textName={'band','policy'},fmt{strcmp(headers,textName{1})}='%s';end
cells=textscan(fid,[fmt{:}],'Delimiter',',','ReturnOnError',false);
scene=cells{strcmp(headers,'scene')}; cpi=cells{strcmp(headers,'cpi')};
band=cells{strcmp(headers,'band')};policy=cells{strcmp(headers,'policy')};
se=cells{strcmp(headers,'se')};rate=cells{strcmp(headers,'rate_mbps')};
out=cells{strcmp(headers,'outage')};active=cells{strcmp(headers,'active_mhz')};
if any(~isfinite(se)) || any(out~=(se<1.5)),error('Invalid efficiency/outage records');end
ids=unique(scene);bands={'wide','cold20','switch'};
methods={'los','reflect','reactive','predict','learned','oracle'};
n=numel(ids); scores=cell(numel(bands),numel(methods));
csv=fopen(fullfile(folder,'policy_summary.csv'),'w');if csv<0,error('Cannot write policy summary');end
summaryGuard=onCleanup(@()fclose(csv));
fprintf(csv,'band,policy,n_scenes,n_cpis,mean_se,mean_mbps,p05_se,outage_pct\n');
for b=1:numel(bands)
    for p=1:numel(methods)
        select=strcmp(band,bands{b}) & strcmp(policy,methods{p});
        [keys,order]=sortrows([scene(select),cpi(select)],[1 2]); yy=se(select);oo=out(select);
        yy=yy(order);oo=oo(order);
        if b==1 && p==1,reference=keys;end
        if isempty(keys) || ~isequal(keys,reference) || size(unique(keys,'rows'),1)~=size(keys,1)
            error('Mismatched scene-CPI cells');
        end
        [~,ix]=ismember(keys(:,1),ids);
        ysort=sort(yy);q=1+0.05*(numel(yy)-1);lo=floor(q);hi=ceil(q);
        q05=ysort(lo)+(q-lo)*(ysort(hi)-ysort(lo));
        scores{b,p}=[accumarray(ix,yy,[],@mean),100*accumarray(ix,oo,[],@mean)];
        fprintf(csv,'%s,%s,%d,%d,%.10g,%.10g,%.10g,%.10g\n',bands{b},methods{p},n, ...
            numel(yy),mean(yy),mean(rate(select)),q05,100*mean(oo));
    end
end
% 用可重复的 bootstrap。每次抽样，各策略取到的场景编号完全相同。
% 区间上下界用最近秩法取第 2.5 和 97.5 百分位。
state=194307; reps=4000; draws=zeros(n,reps);
for j=1:numel(draws)
    state=mod(48271*state,2147483647); draws(j)=1+floor(n*state/2147483647);
end
delta=fopen(fullfile(folder,'paired_effects.csv'),'w');if delta<0,error('Cannot write effects');end
guard=onCleanup(@()fclose(delta));
fprintf(delta,'contrast,band,metric,estimate,lo95,hi95,n_scenes\n');
for b=1:numel(bands)
    for pair={[5 4],[5 3],[4 3],[5 2]}
        p=pair{1};label=[methods{p(1)},'_minus_',methods{p(2)}];
        effect(delta,label,bands{b},scores{b,p(1)}-scores{b,p(2)},draws);
    end
end
for p=[4,5]
    effect(delta,[methods{p},'_cold_minus_wide'],'all',scores{2,p}-scores{1,p},draws);
    % 带宽切换后，把两种历史条件下相同的计分时刻对齐再比较。
    sw=strcmp(band,'switch') & strcmp(policy,methods{p}); cold=strcmp(band,'cold20') & strcmp(policy,methods{p});
    [k1,o1]=sortrows([scene(sw),cpi(sw)]);[k2,o2]=sortrows([scene(cold),cpi(cold)]);
    if ~isequal(k1,k2),error('Unpaired receive histories');end
    aa=active(sw);idx=aa(o1)==20;
    if ~any(idx),error('Missing 20 MHz phase in switch arm');end
    e=se(sw); f=se(cold); v=out(sw);w=out(cold);
    ed=e(o1)-f(o2);od=100*(v(o1)-w(o2)); [~,ii]=ismember(k1(idx,1),ids);
    vals=[accumarray(ii,ed(idx),[],@mean),accumarray(ii,od(idx),[],@mean)];
    effect(delta,[methods{p},'_switch_minus_cold'],'post_switch',vals,draws);
end
end

function effect(fid,name,band,d,draws)
labels={'mean_se','outage_pp'}; reps=size(draws,2);
for j=1:2
    z=d(:,j);b=sort(mean(reshape(z(draws),size(draws)),1));
    fprintf(fid,'%s,%s,%s,%.10g,%.10g,%.10g,%d\n',name,band,labels{j},mean(z), ...
        b(ceil(.025*reps)),b(ceil(.975*reps)),numel(z));
end
end
