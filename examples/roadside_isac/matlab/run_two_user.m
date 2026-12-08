function run_two_user(outDir,fixture)
% RUN_TWO_USER 用固定道路场景，在相同时频资源上比较双流预编码。
% 所有因果策略都能用上一 CPI 的复信道信息。
% 这个实验单独看联合选束，和单用户的感知实验分开跑。
base=fileparts(fileparts(mfilename('fullpath')));
if nargin<1 || isempty(outDir), outDir=fullfile(base,'results'); end
if nargin<2, fixture=fullfile(base,'fixtures','two_user_scenes.csv'); end
if ~exist(outDir,'dir'), mkdir(outDir); end
scenes=read_isac_numbers(fixture,1);
if size(scenes,2)~=15 || any(~isfinite(scenes(:))), error('Invalid two-user fixture'); end
f=((-15.5:15.5)*3.125e6)';  % 名义带宽为 100 MHz，均分为 32 个子带。
steer=-1+((1:16)-0.5)*2/16;
aperture=(0:7)';
weights=exp(1i*pi*aperture*steer)/sqrt(8);
out=fopen(fullfile(outDir,'two_user.csv'),'w');
if out<0, error('Cannot write two_user.csv'); end
cleanup=onCleanup(@()fclose(out));
fprintf(out,'scene,cpi,policy,beam1,beam2,se1,se2,blocked1,blocked2\n');
methods={'independent','joint','joint_risk','oracle_sum'};
for s=1:size(scenes,1)
    pars=scenes(s,:);
    prev=two_channels(pars,0,f,aperture,weights);
    for k=1:12
        [next,blocked]=two_channels(pars,.1*k,f,aperture,weights);
        % 各矩阵的行对应用户 1 的波束，列对应用户 2 的波束。
        [p1,p2]=pair_rates(prev);
        [e1,e2]=pair_rates(next);
        [~,i1]=max(mean(log2(1+prev(:,:,1)),1));
        [~,i2]=max(mean(log2(1+prev(:,:,2)),1));
        choices=[sub2ind(size(p1),i1,i2),best(p1+p2), ...
            best(p1+p2-2*((p1<1.5)+(p2<1.5))),best(e1+e2)];
        for m=1:numel(methods)
            [i,j]=ind2sub(size(p1),choices(m));
            fprintf(out,'%d,%d,%s,%d,%d,%.12g,%.12g,%d,%d\n',pars(1),k,methods{m},i,j, ...
                e1(i,j),e2(i,j),blocked(1),blocked(2));
        end
        prev=next;
    end
end
end

function [power,blocked]=two_channels(q,t,f,aperture,W)
% 和多用户实验共用同一个路侧信道，这里按原实验约定给两条流各分一半功率。
position=[q(2:3)+t*q(4:5);q(6:7)+t*q(8:9)];
[H,blocked]=isac_road_channel(position,q(10:11)+t*q(12:13),q(14:15),f,aperture);
power=zeros(numel(f),size(W,2),2);
for u=1:2
    channel=reshape(permute(H(u,:,:),[3,2,1]),numel(f),numel(aperture));
    power(:,:,u)=.5*abs(channel*W).^2;
end
end

function [e1,e2]=pair_rates(power)
nf=size(power,1);nb=size(power,2);
a=power(:,:,1);b=power(:,:,2);
% 每个子载波的噪声功率归一化为 1，两条数据流相互独立。
s1=bsxfun(@rdivide,reshape(a,nf,nb,1),1+reshape(a,nf,1,nb));
s2=bsxfun(@rdivide,reshape(b,nf,1,nb),1+reshape(b,nf,nb,1));
e1=reshape(mean(log2(1+s1),1),nb,nb);
e2=reshape(mean(log2(1+s2),1),nb,nb);
end

function ix=best(score)
[~,ix]=max(score(:));
end
