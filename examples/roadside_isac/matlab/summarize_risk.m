function summarize_risk(folder)
% SUMMARIZE_RISK 按场景配对，比较风险权重对整带中断的影响。
fid=fopen(fullfile(folder,'risk_trials.csv'),'r');if fid<0,error('No risk trials');end
inGuard=onCleanup(@()fclose(fid));names=strsplit(strtrim(fgetl(fid)),',');
fmt=repmat({'%f'},size(names));fmt{strcmp(names,'band')}='%s';fmt{strcmp(names,'policy')}='%s';
t=textscan(fid,[fmt{:}],'Delimiter',',','ReturnOnError',false);
scene=t{strcmp(names,'scene')};cpi=t{strcmp(names,'cpi')};pol=t{strcmp(names,'policy')};
band=t{strcmp(names,'band')};se=t{strcmp(names,'se')};out=t{strcmp(names,'outage')};ids=unique(scene);
if any(~isfinite(se)) || any(out~=(se<1.5)),error('Invalid risk trial');end
n=numel(ids);reps=4000;state=194307;draws=zeros(n,reps);
for j=1:numel(draws),state=mod(48271*state,2147483647);draws(j)=1+floor(n*state/2147483647);end
f=fopen(fullfile(folder,'risk_effects.csv'),'w');if f<0,error('Cannot write risk effects');end
outGuard=onCleanup(@()fclose(f));
fprintf(f,'band,metric,lambda0,lambda2,delta,lo95,hi95,n_scenes\n');
for b={'wide','cold20','switch'}
    res=cell(1,2);
    for m=1:2
        tag={'risk0','risk2'};sel=strcmp(band,b{1})&strcmp(pol,tag{m});
        [keys,order]=sortrows([scene(sel),cpi(sel)]);y=se(sel);o=out(sel);
        if m==1,base=keys;end
        if isempty(keys)||~isequal(keys,base)||size(unique(keys,'rows'),1)~=size(keys,1),error('Unpaired risk trials');end
        [~,ii]=ismember(keys(:,1),ids);res{m}=[accumarray(ii,y(order),[],@mean),100*accumarray(ii,o(order),[],@mean)];
    end
    metrics={'mean_se','outage_pp'};
    for j=1:2
        a=res{1}(:,j);v=res{2}(:,j);d=v-a;ci=sort(mean(reshape(d(draws),n,reps),1));
        fprintf(f,'%s,%s,%.10g,%.10g,%.10g,%.10g,%.10g,%d\n',b{1},metrics{j},mean(a),mean(v),mean(d),ci(ceil(.025*reps)),ci(ceil(.975*reps)),n);
    end
end
end
