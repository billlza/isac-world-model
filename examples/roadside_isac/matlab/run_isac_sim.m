function run_isac_sim(outdir,nTrain,nTest,mode)
% RUN_ISAC_SIM 在相同道路场景中比较各策略，实际发出的波束会影响该策略后续的回波。
%   例如 run_isac_sim('results',128,192)，基础 MATLAB 就能运行。
% 每个策略保留自己的回波历史。
% 交通轨迹和接收噪声在选束前按场景生成一次，各策略共用。
if nargin<1, outdir=fullfile(pwd,'results'); end
if nargin>=2 && ischar(nTrain) && strcmp(nTrain,'check')
    if ~exist(outdir,'dir'), mkdir(outdir); end
    check_frontend(parameters(),outdir); return;
end
if nargin>=4 && strcmp(mode,'latent')
    if ~isscalar(nTrain) || ~isscalar(nTest) || any(~isfinite([nTrain,nTest])) || ...
            any(fix([nTrain,nTest])~=[nTrain,nTest]) || nTrain<5 || nTrain>500 || nTest<1 || nTest>308
        error('Latent mode requires 5..500 training scenes and 1..308 fresh test scenes');
    end
    if ~exist(outdir,'dir'), mkdir(outdir); end
    run_latent(outdir,parameters(),nTrain,nTest); return;
end
if nargin>=4
    if strcmp(mode,'fresh_controls')
        offset=192; maxScenes=308; coeffFile='latent_coeffs.csv'; output='latent_controls.csv'; risk=false;
    elseif strcmp(mode,'risk')
        offset=0; maxScenes=500; coeffFile='coeffs.csv'; output='risk_trials.csv'; risk=true;
    else
        error('Unknown simulation mode %s',mode);
    end
    if ~isscalar(nTest) || ~isfinite(nTest) || nTest~=fix(nTest) || nTest<1 || nTest>maxScenes
        error('Use integer nTest in the interval 1..%d',maxScenes);
    end
    coef=read_isac_numbers(fullfile(outdir,coeffFile),0);
    if numel(coef)~=9 || any(~isfinite(coef(:))), error('Invalid fitted coefficients'); end
    c=parameters();
    trialfid=open_csv(fullfile(outdir,output),trial_header());
    trialguard=onCleanup(@() fclose(trialfid));
    for i=1:nTest
        scene=offset+i; sc=make_scene(c,500+scene);
        roll_scene(c,sc,scene,false,coef,-1,trialfid,risk);
    end
    return;
end
if nargin<2, nTrain=128; end
if nargin<3, nTest=192; end
if ~isscalar(nTrain) || ~isscalar(nTest) || ~isfinite(nTrain) || ~isfinite(nTest) || ...
        nTrain<5 || nTest<1 || nTrain>500 || nTest>500 || any(fix([nTrain,nTest])~=[nTrain,nTest])
    error('Use integer scene counts: 5 <= nTrain <= 500 and 1 <= nTest <= 500');
end
if ~exist(outdir,'dir'), [ok,msg]=mkdir(outdir); if ~ok, error('%s',msg); end, end
c=parameters();
check_frontend(c,outdir);
trainFile=fullfile(outdir,'train_features.csv');
coefFile=fullfile(outdir,'coeffs.csv');
fid=open_csv(trainFile,'scene,cpi,policy,blocked,x1,x2,x3,x4,x5,x6,x7,x8');
guard=onCleanup(@() fclose(fid));
for scene=1:nTrain
    sc=make_scene(c,scene);
    roll_scene(c,sc,scene,true,zeros(1,9),fid,-1);
end
clear guard
[coef,~]=fit_blockage(trainFile,coefFile);
trial=open_csv(fullfile(outdir,'trials.csv'),trial_header());
trialguard=onCleanup(@() fclose(trial));
geo=open_csv(fullfile(outdir,'scenes.csv'), ...
  'scene,cpi,time_s,ue_x,ue_y,blocker_x,blocker_y,blocker_r,wall_y,wall_xmin,wall_xmax,bounce_x,bounce_y,blocked,reflection_available');
geoguard=onCleanup(@() fclose(geo));
for scene=1:nTest
    sc=make_scene(c,500+scene);
    roll_scene(c,sc,scene,false,coef,-1,trial);
    write_geometry(geo,c,sc,scene);
end
clear trialguard geoguard
meta=open_csv(fullfile(outdir,'run_info.csv'),'train_scenes,test_scenes,train_block_first,test_block_first,steps,warmup,switch_cpi,dt_s,tx_mhz,reference_fraction,net_se_outage');
metaguard=onCleanup(@() fclose(meta));
fprintf(meta,'%d,%d,1,501,%d,4,17,%.12g,100,0.125,1.5\n',nTrain,nTest,c.steps,c.dt);
fprintf('Wrote %d training scenes and %d paired test scenes to %s\n',nTrain,nTest,outdir);
end

function write_geometry(geo,c,sc,scene)
    g=[repmat(scene,c.steps,1),(1:c.steps)',sc.t,sc.ue,sc.bl, ...
       repmat([sc.radius,c.wall,sc.xmin,sc.xmax],c.steps,1),sc.bounce, ...
       repmat(c.wall,c.steps,1),sc.block,sc.refl];
    fprintf(geo,'%d,%d,%.9g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%d\n',g.');
end

function run_latent(outdir,c,nTrain,nTest)
% 对每个已完成的 CPI，记录它的回波表示和实际执行的动作。
% 下一帧的预训练目标只用参考符号构造，与下一次选束无关。
n=(c.steps-4)*nTrain;
H=zeros(n,68); G=zeros(n,8); Tnext=zeros(n,16); Tnow=Tnext;
y=zeros(n,1); sceneIds=y; cpis=y;
for scene=1:nTrain
    sc=make_scene(c,scene);
    rows=(scene-1)*(c.steps-4)+(1:c.steps-4);
    b=roll_scene(c,sc,scene,true,zeros(1,9),-1,-1,false,struct());
    H(rows,:)=b.H; G(rows,:)=b.G; Tnext(rows,:)=b.Tnext; Tnow(rows,:)=b.Tnow;
    y(rows)=sc.block(5:end); sceneIds(rows)=scene; cpis(rows)=5:c.steps;
end
% 每次按这次指定的训练场景重新拟合。
% 输出目录可以独立指定。
% 这样 quick 和 full 的场景数不同时，也不会沿用上一次的权重。
latentTrain=fullfile(outdir,'latent_geometry_train.csv');
fid=open_csv(latentTrain,'scene,cpi,policy,blocked,x1,x2,x3,x4,x5,x6,x7,x8');
guard=onCleanup(@() fclose(fid));
fprintf(fid,['%d,%d,predict,%d',repmat(',%.14g',1,8),'\n'],[sceneIds,cpis,y,G].');
clear guard
[coef,~]=fit_blockage(latentTrain,fullfile(outdir,'latent_coeffs.csv'));
save(fullfile(outdir,'latent_inputs.mat'),'H','Tnext','Tnow','G','y','sceneIds','cpis','-v7');
[models,stats]=fit_rf_latent(H,Tnext,Tnow,G,y,sceneIds,coef);
save(fullfile(outdir,'latent_models.mat'),'models','coef','-v7');
stats.n_train_scenes=nTrain; stats.n_test_scenes=nTest;
stats.test_scene_first=193; stats.test_stream_first=693; stats.scored_frames=c.steps-4;
fid=fopen(fullfile(outdir,'latent_stats.json'),'w');
if fid<0, error('Cannot write latent_stats.json'); end
guard=onCleanup(@() fclose(fid)); fprintf(fid,'%s\n',jsonencode(stats)); clear guard
trial=open_csv(fullfile(outdir,'latent_trials.csv'),trial_header());
tguard=onCleanup(@() fclose(trial));
geo=open_csv(fullfile(outdir,'latent_scenes.csv'), ...
  'scene,cpi,time_s,ue_x,ue_y,blocker_x,blocker_y,blocker_r,wall_y,wall_xmin,wall_xmax,bounce_x,bounce_y,blocked,reflection_available');
gguard=onCleanup(@() fclose(geo));
for i=1:nTest
    scene=192+i; sc=make_scene(c,500+scene);
    roll_scene(c,sc,scene,false,coef,-1,trial,false,models);
    write_geometry(geo,c,sc,scene);
end
fprintf('Wrote closed-loop RF latent test on %d new scenes to %s\n',nTest,outdir);
end

function h=trial_header()
h='scene,cpi,time_s,band,policy,active_mhz,blocked,reflection_available,beam,se,rate_mbps,outage,decision_cpi,previous_beam,oracle_se';
end

function fid=open_csv(path,header)
fid=fopen(path,'w');
if fid<0, error('Cannot open output %s',path); end
fprintf(fid,'%s\n',header);
end

function c=parameters()
c.c=299792458; c.fc=28e9; c.dt=.1; c.steps=32;
c.nrx=8; c.ntx=8; c.nk=50; c.noise=.84; c.wall=14;
c.f=(-24.5:24.5)*2e6; c.tones={1:50,21:30};
c.beams=(-15:2:15)/16; c.sgrid=(-.54:.03:.54).'; c.rgrid=11:1.25:56;
c.poolS=pool_bins(numel(c.sgrid)); c.poolR=pool_bins(numel(c.rgrid));
c.near=find(c.rgrid<=29); c.far=find(c.rgrid>=30);
c.snr=10^(17/10); c.rref=38; c.wall_power=.24; c.block_power=.01;
rx=0:c.nrx-1;
c.angle=exp(-1i*pi*c.sgrid*rx)/c.nrx;
for j=1:2
    f=c.f(c.tones{j}).';
    c.delay{j}=exp(4i*pi*f*c.rgrid/c.c)/numel(f);
end
% 在素数域中用本原元作乘子，可以直接跳到所需的随机数位置。
% 每块包含 60,000 个均匀随机数。
% 包括跳步在内的模乘积都小于 2^52，可以用双精度精确表示。
c.modulus=67108859; c.mult=131072; c.stride=60000; c.seed=19790428;
n=64+4*c.nrx*c.nk*c.steps;
c.powers=zeros(n,1); v=1;
for j=1:n, v=mod(v*c.mult,c.modulus); c.powers(j)=v; end
c.jump=modpow(c.mult,c.stride,c.modulus);
end

function W=pool_bins(N)
% 沿离散网格划分连续的等宽区间，每行对一个区间求平均。
% 每段包含两个端点。每个像素只参与一次计算。
W=zeros(4,N);
for i=1:4
    cols=floor((i-1)*N/4)+1:floor(i*N/4); W(i,cols)=1/numel(cols);
end
end

function y=modpow(x,n,p)
y=1;
while n>0
    if mod(n,2)==1, y=mod(y*x,p); end
    x=mod(x*x,p); n=floor(n/2);
end
end

function sc=make_scene(c,index)
start=mod(c.seed*modpow(c.jump,index-1,c.modulus),c.modulus);
u=mod(start*c.powers,c.modulus)/c.modulus;
sc.t=(0:c.steps-1)'*c.dt; tc=sc.t-1.55;
x=38+8*(u(1)-.5)+3*(u(2)-.5)*tc;
y=10*(u(3)-.5)+3.2*(u(4)-.5)*tc+.35*sin(1.4*tc+2*pi*u(5));
xb=(.47+.18*u(6))*x+.32*sin(tc+2*pi*u(7));
cross=-.85+4.9*u(8);
v=(1.4+3.1*u(9))*(2*(u(10)>.5)-1);
sep=v*(sc.t-cross)+.45*(sin(1.45*(sc.t-cross)+2*pi*u(11))-sin(2*pi*u(11)));
yb=xb.*y./x+sep;
sc.radius=.95+.8*u(12);
sc.xmin=10+5*u(13); sc.xmax=20.5+5.5*u(14);
sc.phase=2*pi*u(15);
sc.phaseUE=2*pi*u(16); sc.phaseBL=2*pi*u(17);
sc.ue=[x,y]; sc.bl=[xb,yb]; sc.block=false(c.steps,1);
sc.refl=false(c.steps,1); sc.bounce=zeros(c.steps,1);
% 各向同性参考符号和 7 个数据符号的平均量使用独立的高斯接收噪声。
% 两种接收掩码从同一组子载波样本中取值。
a=u(65:2:end); b=u(66:2:end);
z=sqrt(-log(a)).*exp(2i*pi*b);
sc.noise=reshape(z,c.nrx,c.nk,2,c.steps);
for j=1:c.steps
    [sc.block(j),sc.refl(j),sc.bounce(j)]=visibility(c,sc.ue(j,:),sc.bl(j,:),sc);
end
end

function yes=hit_segment(a,b,center,radius)
delta=b-a; q=min(1,max(0,sum((center-a).*delta)/max(eps,sum(delta.^2))));
yes=sum((center-a-q*delta).^2)<=radius^2;
end

function [blocked,refl,bounce]=visibility(c,ue,bl,sc)
bounce=c.wall*ue(1)/(2*c.wall-ue(2)); p=[bounce,c.wall];
blocked=hit_segment([0,0],ue,bl,sc.radius);
refl=(bounce>=sc.xmin && bounce<=sc.xmax && ...
      ~hit_segment([0,0],p,bl,sc.radius) && ~hit_segment(p,ue,bl,sc.radius));
end

function g=tx_gain(c,s)
% 阵列响应归一化为单位范数，发射导向向量用单位功率。
g=mean(exp(1i*pi*(0:c.ntx-1).'*(c.beams-s)),1);
end

function [su,sr,ru,rr]=paths(c,ue)
ru=hypot(ue(1),ue(2)); su=ue(2)/ru;
imageY=2*c.wall-ue(2); rr=hypot(ue(1),imageY); sr=imageY/rr;
end

function rates=executed_se(c,sc,k)
[su,sr,ru,rr]=paths(c,sc.ue(k,:));
gu=tx_gain(c,su); gr=tx_gain(c,sr);
% 把 38 m 处畅通且对准时的平均功率归一化到 17 dB。
% 50 个数据子载波共用同一个发射向量 w。
au=sqrt(c.snr)*(c.rref/ru)*sqrt(1-(1-c.block_power)*sc.block(k));
ar=sqrt(c.snr*c.wall_power)*(c.rref/rr)*double(sc.refl(k));
% 直达径的公共载波相位在计算 |h^H w|^2 时抵消。
ph=exp(1i*sc.phase-2i*pi*(c.fc+c.f(:))*(rr-ru)/c.c);
h=au*ones(c.nk,1)*gu+ar*ph*gr;
rates=(7/8)*mean(log2(1+abs(h).^2),1);
end

function [A,R,illum]=echo_path(c,rad,amp,phase,band)
r=hypot(rad(1),rad(2)); s=rad(2)/r;
A=c.angle*exp(1i*pi*(0:c.nrx-1).'*s);
f=c.f(c.tones{band});
R=amp*(c.rref/r)^2*exp(1i*phase-4i*pi*c.fc*r/c.c)* ...
   (exp(-4i*pi*f*r/c.c)*c.delay{band});
illum=tx_gain(c,s);
end

function [uxy,bxy,packed,refPacked]=map_peaks(c,sc,k,band,actions)
% 用扫描字典对单站复回波做匹配。
% 这里按因子计算，和逐个构造秩一的接收天线×频率回波
% 再计算 A*Y*D 在代数上等价。
[au,ru,gu]=echo_path(c,sc.ue(k,:),1-(1-c.block_power)*sc.block(k),sc.phaseUE,band);
[ab,rb,gb]=echo_path(c,sc.bl(k,:),.43,sc.phaseBL,band);
eu=au*ru; eb=ab*rb;
n=sc.noise(:,c.tones{band},:,k);
nr=c.noise*c.angle*n(:,:,1)*c.delay{band};
nd=c.noise/sqrt(7)*c.angle*n(:,:,2)*c.delay{band};
ref=abs((eu+eb)/sqrt(c.ntx)+nr).^2;
uxy=zeros(numel(actions),2); bxy=uxy;
if nargout>2
    packed=zeros(numel(actions),16);
    refPacked=reshape(c.poolS*log1p(ref)*c.poolR.',1,16);
end
for j=1:numel(actions)
    a=actions(j);
    power=ref+7*abs(gu(a)*eu+gb(a)*eb+nd).^2;
    if nargout>2, packed(j,:)=reshape(c.poolS*log1p(power)*c.poolR.',1,16); end
    uxy(j,:)=peak(c,power,c.far);
    bxy(j,:)=peak(c,power,c.near);
end
end

function xy=peak(c,power,bins)
gate=power(:,bins); [~,i]=max(gate(:)); [ang,col]=ind2sub(size(gate),i);
rngbin=bins(col); s=c.sgrid(ang); r=c.rgrid(rngbin);
if ang>1 && ang<numel(c.sgrid)
    s=s+(c.sgrid(2)-c.sgrid(1))*peakshift(power(ang-1,rngbin),power(ang,rngbin),power(ang+1,rngbin));
end
if col>1 && col<numel(bins)
    r=r+(c.rgrid(2)-c.rgrid(1))*peakshift(power(ang,rngbin-1),power(ang,rngbin),power(ang,rngbin+1));
end
xy=r*[sqrt(max(0,1-s^2)),s];
end

function dx=peakshift(lo,mid,hi)
d=2*mid-lo-hi;
if d>eps, dx=max(-.5,min(.5,.5*(hi-lo)/d)); else, dx=0; end
end

function [now,fut,d0,dp,features]=track(c,history,radius)
% 用四个等间隔观测做最小二乘，在最后一个采样时刻取截距，再外推到 t+dt。
% 历史记录依次存用户和遮挡物的 x/y 坐标，用距离门区分两者。
wt0=[-.2,.1,.4,.7]; wtf=[-.5,0,.5,1.0];
now=wt0*history; fut=wtf*history;
s=(history(:,1).*history(:,4)-history(:,2).*history(:,3))./hypot(history(:,1),history(:,2));
d0=wt0*s; dp=wtf*s;
vel=(dp-d0)/c.dt;
res=s-(d0+(-3:0)'*c.dt*vel); resid=sqrt(mean(res.^2));
features=[abs(dp)/radius,abs(d0)/radius,resid/radius,sign(d0)*vel/radius,abs(vel)/radius, ...
    hypot(fut(1),fut(2)),hypot(fut(3),fut(4)),abs(dp)*resid/radius^2];
end

function se=phase_average(pl,pr)
% 相位 phi 未知且均匀分布，对 log2(1+Sl+Sr+2sqrt(Sl*Sr)cos(phi)) 求期望。
a=1+pl+pr;
se=(7/8)*log2((a+sqrt(max(0,a.^2-4*pl.*pr)))/2);
end

function a=choose(c,sc,history,policy,coef,predictedProb)
[now,fut,d0,dp,features]=track(c,history,sc.radius);
if policy<=3, st=now; d=d0; else, st=fut; d=dp; end
[su,sr,ru,rr]=paths(c,st(1:2));
if policy<=2
    if policy==1, dir=su; else, dir=sr; end
    [~,a]=min(abs(c.beams-dir)); return;
end
[~,wallOK,~]=visibility(c,st(1:2),st(3:4),sc);
pl=c.snr*(c.rref/ru)^2*abs(tx_gain(c,su)).^2;
pr=c.snr*c.wall_power*(c.rref/rr)^2*abs(tx_gain(c,sr)).^2*wallOK;
if nargin>=6
    prob=predictedProb;
elseif policy>=6
    prob=.5*(1+tanh(([1,features]*coef(:))/2));
else
    % 根据远近关系，把遮挡物放在基站和当前服务用户之间。
    prob=double(abs(d)<=sc.radius);
end
if policy==7 || policy==8
    % 每种双径假设只有一个未知的公共载波与反射相位项。
    % 100 MHz 带内的相位随频率怎么变，由预测的额外时延决定。
    % 对相位积分，求整带平均频谱效率低于目标值的概率。
    [mu0,q0]=phase_risk(c,su,sr,ru,rr,pl,pr);
    [mu1,q1]=phase_risk(c,su,sr,ru,rr,c.block_power*pl,pr);
    lambda=2*double(policy==8);
    score=(1-prob)*(mu0-lambda*q0)+prob*(mu1-lambda*q1);
else
    score=(1-prob)*phase_average(pl,pr)+prob*phase_average(c.block_power*pl,pr);
end
[~,a]=max(score);
end

function [mu,q]=phase_risk(c,su,sr,ru,rr,pl,pr)
if ~any(pr)
    mu=(7/8)*log2(1+pl); q=double(mu<1.5); return;
end
% 对每个候选波束，用假设的直达径和反射径方向算出两条路径的发射增益相位差。
delta=angle(tx_gain(c,sr))-angle(tx_gain(c,su));
delay=-2*pi*(c.f(:)/c.c)*(rr-ru);
nodes=(2*pi/16)*((0:15)+.5);
rotation=reshape(exp(1i*bsxfun(@plus,delay,nodes)),[],1);
cross=2*sqrt(pl.*pr).*exp(1i*delta);
power=bsxfun(@plus,1+pl+pr,real(rotation*cross));
realized=(7/8)*reshape(mean(reshape(log2(max(1,power)),numel(delay),16,[]),1),16,[]);
mu=mean(realized,1); q=mean(realized<1.5,1);
end

function batch=roll_scene(c,sc,id,training,coef,trainfid,trialfid,risk,models)
if nargin<8, risk=false; end
latent=(nargin>=9); batch=[];
bandNames={'wide','cold20','switch'};
polNames={'los','reflect','reactive','predict','oracle','learned','risk0','risk2','latent_current','latent_future'};
if latent && ~training
    bands=repelem(1:3,3); policies=repmat([6,9,10],1,3);
elseif risk
    bands=repelem(1:3,2); policies=repmat([7,8],1,3);
elseif training
    bands=1; policies=4;
else
    bands=repelem(1:3,6); policies=repmat(1:6,1,3);
end
n=numel(bands); hist=zeros(4,4,n); pending=8*ones(1,n); previous=pending;
savedFeatures=zeros(n,8);
if latent
    rfHist=zeros(4,17,n);
    if training
        batch.H=zeros(c.steps-4,68); batch.G=zeros(c.steps-4,8);
        batch.Tnext=zeros(c.steps-4,16); batch.Tnow=batch.Tnext;
        lastRef=zeros(1,16);
    end
end
warm=[7,9,8,10];
for k=1:c.steps
    active=ones(1,n); active(bands==2 | (bands==3 & k>=17))=2;
    truth=executed_se(c,sc,k); [upper,oracle]=max(truth);
    if k<=4, actions=warm(k)*ones(1,n); else, actions=pending; actions(policies==5)=oracle; end
    if k>4
        if training && latent
            batch.H(k-4,:)=reshape(rfHist(:,:,1).',1,[]);
            batch.G(k-4,:)=savedFeatures(1,:); batch.Tnow(k-4,:)=lastRef;
        elseif training
            fprintf(trainfid,['%d,%d,predict,%d',repmat(',%.14g',1,8),'\n'],id,k,sc.block(k),savedFeatures(1,:));
        else
            for j=1:n
                a=actions(j); eta=truth(a);
                lag=1-double(policies(j)==5);
                fprintf(trialfid,'%d,%d,%.8g,%s,%s,%d,%d,%d,%d,%.13g,%.13g,%d,%d,%d,%.13g\n', ...
                    id,k,sc.t(k),bandNames{bands(j)},polNames{policies(j)}, ...
                    100-80*(active(j)==2),sc.block(k),sc.refl(k),a,eta,100*eta, ...
                    eta<1.5,k-lag,previous(j),upper);
            end
        end
    end
    if k==c.steps && ~(latent && training), break; end
    for q=1:2
        % 全知上界直接用已知信息在码本里选束，不走观测驱动的决策流程。
        use=find(active==q & policies~=5);
        if isempty(use), continue; end
        uniqueActions=unique(actions(use));
        if latent
            [uxy,bxy,packed,refPacked]=map_peaks(c,sc,k,q,uniqueActions);
            if training
                lastRef=refPacked;
                if k>4, batch.Tnext(k-4,:)=refPacked; end
            end
        else
            [uxy,bxy]=map_peaks(c,sc,k,q,uniqueActions);
        end
        for jj=1:numel(use)
            j=use(jj);
            a=find(uniqueActions==actions(j),1);
            hist(:,:,j)=[hist(2:end,:,j);uxy(a,:),bxy(a,:)];
            if latent, rfHist(:,:,j)=[rfHist(2:end,:,j);packed(a,:),c.beams(actions(j))]; end
            if k>=4 && k<c.steps
                if training || (latent && policies(j)>=9)
                    [~,~,~,~,savedFeatures(j,:)]=track(c,hist(:,:,j),sc.radius);
                end
                if latent && policies(j)>=9
                    if policies(j)==9, model=models.current; else, model=models.future; end
                    Hrow=reshape(rfHist(:,:,j).',1,[]);
                    p=rf_blockage_prob(model,Hrow,savedFeatures(j,:));
                    pending(j)=choose(c,sc,hist(:,:,j),policies(j),coef,p);
                else
                    pending(j)=choose(c,sc,hist(:,:,j),policies(j),coef);
                end
            end
        end
    end
    previous=actions;
end
end

function check_frontend(c,outdir)
% 固定一个场景，显式构造原始复数回波阵列。
% 分别用两种带宽掩码核对因子化匹配前端的输出。
sc=make_scene(c,1); k=13;
xyz=[sc.ue(k,:); sc.bl(k,:)]; rho=[1-(1-c.block_power)*sc.block(k),.43];
ph=[sc.phaseUE,sc.phaseBL];
errors=zeros(2,2); beams=[4,11]; peakError=zeros(2,2);
for q=1:2
    f=c.f(c.tones{q}); rngNoise=sc.noise(:,c.tones{q},:,k);
    cube=zeros(c.nrx,numel(f),2);
    for j=1:2
        pos=xyz(j,:); r=norm(pos); sine=pos(2)/r;
        rx=exp(1i*pi*(0:c.nrx-1).'*sine); de=exp(-4i*pi*f*r/c.c);
        cube(:,:,j)=rho(j)*(c.rref/r)^2*exp(1i*ph(j)-4i*pi*c.fc*r/c.c)*(rx*de);
    end
    [gu,gb]=deal(tx_gain(c,xyz(1,2)/norm(xyz(1,:))),tx_gain(c,xyz(2,2)/norm(xyz(2,:))));
    [a1,r1]=echo_path(c,xyz(1,:),rho(1),ph(1),q);
    [a2,r2]=echo_path(c,xyz(2,:),rho(2),ph(2),q);
    [ue,bl]=map_peaks(c,sc,k,q,beams);
    for j=1:2
        w=beams(j);
        raw=gu(w)*cube(:,:,1)+gb(w)*cube(:,:,2)+c.noise/sqrt(7)*rngNoise(:,:,2);
        rawRef=(cube(:,:,1)+cube(:,:,2))/sqrt(c.ntx)+c.noise*rngNoise(:,:,1);
        actual=c.angle*raw*c.delay{q};
        fac=gu(w)*a1*r1+gb(w)*a2*r2+c.noise/sqrt(7)*c.angle*rngNoise(:,:,2)*c.delay{q};
        errors(q,j)=norm(actual-fac,'fro')/norm(actual,'fro');
        power=abs(c.angle*rawRef*c.delay{q}).^2+7*abs(actual).^2;
        peakError(q,j)=max(abs([ue(j,:)-peak(c,power,c.far),bl(j,:)-peak(c,power,c.near)]));
    end
end
phi=2*pi*(0:4095)/4096;
test=mean((7/8)*log2(1+abs(sqrt(14)+sqrt(7)*exp(1i*phi)).^2));
phaseError=abs(phase_average(14,7)-test);
if max(errors(:))>1e-12 || max(peakError(:))>1e-9 || phaseError>1e-12
    error('RF operator identity failed');
end
fid=open_csv(fullfile(outdir,'operator_checks.csv'),...
    'max_relative_complex_map_error,max_detected_coordinate_error_m,mean_phase_se_error');
guard=onCleanup(@() fclose(fid));
fprintf(fid,'%.12g,%.12g,%.12g\n',max(errors(:)),max(peakError(:)),phaseError);
end
