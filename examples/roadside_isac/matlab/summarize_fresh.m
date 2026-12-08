function summarize_fresh(dataDir,outDir)
% SUMMARIZE_FRESH 在同一批新测试轨迹上比较八种策略。
%   summarize_fresh(dataDir) 在 dataDir 中写出 fresh_all_policies.csv
%   和 fresh_control_effects.csv。可以用第二个参数指定输出目录。
%   基础 MATLAB 或 GNU Octave 都能运行。
if nargin < 1, dataDir = fullfile(fileparts(fileparts(mfilename('fullpath'))),'results'); end
if nargin < 2, outDir = dataDir; end
controls = read_trials(fullfile(dataDir,'latent_controls.csv'));
models = read_trials(fullfile(dataDir,'latent_trials.csv'));

% 把两份日志里共有的策略按带宽、场景、CPI 排序，再逐字段核对。
% 即使平均速率相同，实际发束的历史不同也能查出来。
bands = {'cold20','switch','wide'};
for b = 1:numel(bands)
    [a,~] = policy_rows(controls,bands{b},'learned');
    [c,~] = policy_rows(models,bands{b},'learned');
    if isempty(a) || ~isequal(a,c)
        error('summarize_fresh:pairing','Common learned policy differs in %s.',bands{b});
    end
end
controlNames = {'learned','los','oracle','predict','reactive','reflect'};
modelNames = {'latent_current','latent_future','learned'};
assert_names(controls,bands,controlNames);
assert_names(models,bands,modelNames);
methods = sort([controlNames,{'latent_current','latent_future'}]);
summary = zeros(numel(bands),numel(methods),5);
scores = cell(numel(bands),numel(methods));
reference = [];
for b = 1:numel(bands)
    for p = 1:numel(methods)
        if ismember(methods(p),{'latent_current','latent_future'})
            source = models;
        else
            source = controls;
        end
        [rows,keys] = policy_rows(source,bands{b},methods{p});
        if isempty(reference), reference = keys; end
        if isempty(keys) || ~isequal(keys,reference) || size(unique(keys,'rows'),1) ~= size(keys,1)
            error('summarize_fresh:cohort','Missing, duplicated or unpaired observations.');
        end
        [ids,~,group] = unique(keys(:,1));
        rates = rows(:,source.rate);
        outage = rows(:,source.outage);
        se = rows(:,source.se);
        if any(outage ~= (se < 1.5)) || any(abs(rates-100*se) > 1e-8)
            error('summarize_fresh:metric','Inconsistent throughput or outage record.');
        end
        scores{b,p} = [accumarray(group,rates,[],@mean),100*accumarray(group,outage,[],@mean)];
        summary(b,p,:) = [numel(ids),numel(se),mean(rates),100*mean(outage),percentile(sort(se),.05)];
    end
end

if ~exist(outDir,'dir')
    [ok,msg] = mkdir(outDir);
    if ~ok, error('summarize_fresh:directory','%s',msg); end
end
fid = open_output(outDir,'fresh_all_policies.csv');
guard = onCleanup(@() fclose(fid));
fprintf(fid,'band,policy,scenes,cpis,mean_mbps,outage_pct,p05_se\n');
for b = 1:numel(bands)
    for p = 1:numel(methods)
        values = reshape(summary(b,p,:),1,[]);
        fprintf(fid,'%s,%s,%d,%d,%.10g,%.10g,%.10g\n',bands{b},methods{p},values);
    end
end
clear guard

n = size(scores{1,1},1);
repetitions = 4000;
draws = zeros(n,repetitions);
state = 194307;
for i = 1:numel(draws)
    state = mod(48271*state,2147483647);
    draws(i) = 1+floor(n*state/2147483647);
end
fid = open_output(outDir,'fresh_control_effects.csv');
guard = onCleanup(@() fclose(fid));
fprintf(fid,'band,model,reference,metric,scenes,change,lo95,hi95\n');
orderedBands = {'wide','cold20','switch'};
modelsCompared = {'latent_current','latent_future'};
references = {'reactive','los','predict','reflect'};
metrics = {'mean_mbps','outage_pp'};
for bi = 1:numel(orderedBands)
    b = find(strcmp(bands,orderedBands{bi}));
    for m = 1:numel(modelsCompared)
        model = find(strcmp(methods,modelsCompared{m}));
        for r = 1:numel(references)
            ref = find(strcmp(methods,references{r}));
            delta = scores{b,model}-scores{b,ref};
            for j = 1:numel(metrics)
                v = delta(:,j);
                sampled = sort(mean(reshape(v(draws),n,repetitions),1));
                fprintf(fid,'%s,%s,%s,%s,%d,%.10g,%.10g,%.10g\n', ...
                    bands{b},methods{model},methods{ref},metrics{j},n,mean(v), ...
                    percentile(sampled,.025),percentile(sampled,.975));
            end
        end
    end
end
end

function data = read_trials(path)
fid = fopen(path,'r');
if fid < 0, error('summarize_fresh:input','Cannot open %s.',path); end
guard = onCleanup(@() fclose(fid));
header = strsplit(strtrim(fgetl(fid)),',');
expected = {'scene','cpi','time_s','band','policy','active_mhz','blocked', ...
    'reflection_available','beam','se','rate_mbps','outage','decision_cpi','previous_beam','oracle_se'};
if ~isequal(header,expected), error('summarize_fresh:header','Unexpected columns in %s.',path); end
fmt = repmat({'%f'},size(header));
fmt(4:5) = {'%s','%s'};
fields = textscan(fid,[fmt{:}],'Delimiter',',','ReturnOnError',false);
numeric = ~ismember(header,{'band','policy'});
data.band = fields{4}; data.policy = fields{5}; data.values = [fields{numeric}];
numbers = header(numeric);
data.scene = find(strcmp(numbers,'scene')); data.cpi = find(strcmp(numbers,'cpi'));
data.rate = find(strcmp(numbers,'rate_mbps')); data.outage = find(strcmp(numbers,'outage'));
data.se = find(strcmp(numbers,'se'));
if any(~isfinite(data.values(:))), error('summarize_fresh:input','Nonfinite record in %s.',path); end
end

function assert_names(source,bands,methods)
if ~isequal(sort(unique(source.band)),sort(bands(:))) || ...
        ~isequal(sort(unique(source.policy)),sort(methods(:)))
    error('summarize_fresh:labels','Unexpected band or policy names.');
end
end

function [rows,keys] = policy_rows(data,band,method)
select = strcmp(data.band,band) & strcmp(data.policy,method);
rows = sortrows(data.values(select,:),[data.scene,data.cpi]);
keys = rows(:,[data.scene,data.cpi]);
end

function value = percentile(sorted,p)
at = 1 + p*(numel(sorted)-1);
lo = floor(at); hi = ceil(at);
value = sorted(lo)+(at-lo)*(sorted(hi)-sorted(lo));
end

function fid = open_output(folder,name)
fid = fopen(fullfile(folder,name),'w');
if fid < 0, error('summarize_fresh:output','Cannot write %s in %s.',name,folder); end
end
