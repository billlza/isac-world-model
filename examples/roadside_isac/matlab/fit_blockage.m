function [raw,stats] = fit_blockage(trainCsv,coeffCsv)
% FIT_BLOCKAGE 用决策时已有的宽带跟踪结果估计执行时的遮挡概率。
% CSV 列顺序为 scene,cpi,policy,blocked,x1,...,x8。
% 系数按特征的原始单位给出。每隔五个场景留出一个完整场景做诊断。
fid = fopen(trainCsv,'r');
if fid < 0, error('Cannot open training rows: %s',trainCsv); end
closeInput = onCleanup(@() fclose(fid));
header = strtrim(fgetl(fid));
if ~strcmp(header,'scene,cpi,policy,blocked,x1,x2,x3,x4,x5,x6,x7,x8')
    error('Unexpected training CSV columns in %s',trainCsv);
end
col = textscan(fid,['%f%f%s%f',repmat('%f',1,8)],'Delimiter',',','ReturnOnError',false);
scene = col{1}; y = col{4}; x = [col{5:12}];
if isempty(y) || any(~isfinite([scene; y; x(:)])) || any(y ~= 0 & y ~= 1)
    error('Empty or invalid blockage training record');
end
ids = unique(scene); valIDs = ids(5:5:end);
isVal = ismember(scene,valIDs); inFit = ~isVal;
if numel(ids)<5 || numel(unique(y(inFit)))~=2
    error('Need at least five training scenes and both classes in the fit split');
end
center = mean(x(inFit,:),1);
scale = std(x(inFit,:),1,1); scale(scale<1e-8)=1;
A = [ones(numel(y),1),bsxfun(@rdivide,bsxfun(@minus,x,center),scale)];
F = A(inFit,:); target = y(inFit); n = numel(target);
alpha = 0.01; reg = diag([0,ones(1,8)]); theta = zeros(9,1);
for it=1:80
    z=F*theta; prob=.5*(1+tanh(z/2));
    g=F'*(prob-target)/n+alpha*reg*theta;
    if norm(g,Inf)<1e-9, break; end
    Hess=F' * bsxfun(@times,F,prob.*(1-prob))/n + alpha*reg;
    direction=Hess\g; old=objective(F,target,theta,alpha); step=1;
    while objective(F,target,theta-step*direction,alpha)>old-1e-4*step*(g'*direction)
        step=step/2;
        if step<1e-10, error('Blockage fit failed line search'); end
    end
    theta=theta-step*direction;
end
fitProb=.5*(1+tanh(F*theta/2)); grad=F'*(fitProb-target)/n+alpha*reg*theta;
if norm(grad,Inf)>=1e-8, error('Blockage fit did not converge'); end
slopes=theta(2:end)./scale'; raw=[theta(1)-center*slopes; slopes]';
v=.5*(1+tanh((A(isVal,:)*theta)/2));yv=y(isVal);
stats=struct('fit_scenes',sum(~ismember(ids,valIDs)),'validation_scenes',numel(valIDs), ...
    'fit_rows',n,'validation_rows',sum(isVal),'fit_prevalence',mean(target), ...
    'validation_prevalence',mean(yv),'validation_brier',mean((v-yv).^2), ...
    'prevalence_only_validation_brier',mean((mean(target)-yv).^2), ...
    'alpha',alpha,'gradient_inf',norm(grad,Inf),'fit_iterations',it);
out=fopen(coeffCsv,'w'); if out<0, error('Cannot write %s',coeffCsv); end
closeOut=onCleanup(@() fclose(out));
fprintf(out,'%.17g',raw(1)); fprintf(out,',%.17g',raw(2:end)); fprintf(out,'\n');
diagFile=fopen([coeffCsv,'.stats.json'],'w');
if diagFile<0, error('Cannot write diagnostics'); end
closeDiag=onCleanup(@() fclose(diagFile)); fprintf(diagFile,'%s\n',jsonencode(stats));
end

function loss=objective(A,y,theta,alpha)
z=A*theta;
loss=mean(max(z,0)+log1p(exp(-abs(z)))-y.*z) + .5*alpha*sum(theta(2:end).^2);
end
