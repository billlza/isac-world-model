function summary = run_multiuser(outDir,userCounts,sceneCount,seed,floorSE,outageCost)
% RUN_MULTIUSER 用同一批移动用户和导频观测，对比单站下行的九种传输策略。
% 从工程根目录运行 run_paper('multiuser')。也可以直接指定输出目录、用户数、场景数和种子。
% 第五个参数是每用户净频谱效率门限，第六个参数是一次预计中断的代价，两者单位均为 bit/s/Hz。
if nargin<6, outageCost = 2; end
if nargin<5, floorSE = 1.5; end
if nargin<2, userCounts = [2 4 8]; end
if nargin<3, sceneCount = 128; end
if nargin<4, seed = 27012801; end
validateattributes(userCounts,{'numeric'},{'vector','real','integer','>=',2,'<=',8});
validateattributes(sceneCount,{'numeric'},{'real','scalar','integer','>=',2,'finite'});
validateattributes(seed,{'numeric'},{'real','scalar','integer','nonnegative','<=',2^32-1-3*sceneCount});
validateattributes(floorSE,{'numeric'},{'real','scalar','finite','positive'});
validateattributes(outageCost,{'numeric'},{'real','scalar','finite','nonnegative'});
assert(numel(unique(userCounts))==numel(userCounts),'ISAC:Counts','用户数不能重复。');
[ok,msg,id] = mkdir(outDir);
if ~ok || ~isempty(id), error('ISAC:Directory','请使用新的输出目录 %s。%s',outDir,msg); end
cfg = struct('seed',seed,'sceneCount',sceneCount,'userCounts',userCounts,'steps',12,'max_eligible_deferrals',2, ...
    'interval_s',.1,'decision_after_capture_s',.05,'max_age_s',.3, ...
    'arrival_fast_s',.025,'arrival_slow_s',.125,'drop_prob',.08,'slow_if_received_prob',.12, ...
    'pilot_energy_over_noise',10,'resource_units',64,'guard_units_per_switch',1,'floor_se',floorSE,'outage_cost',outageCost, ...
    'antenna_count',8,'beam_count',16,'bandwidth_Hz',100e6,'tones',32);
methods = ["independent","joint_risk","tdma","hybrid_mrt","hybrid_rzf","alarm_rzf","wide_slnr","grouped_slnr","service_scheduler"];
aperture = (0:cfg.antenna_count-1)';
codebook = exp(1i*pi*aperture*(-1+((1:cfg.beam_count)-.5)*2/cfg.beam_count))/sqrt(numel(aperture));
offsetHz = (((1:cfg.tones)-.5)/cfg.tones-.5)'*cfg.bandwidth_Hz;
captureTimes = (0:cfg.steps-1)*cfg.interval_s;
warm_up(methods,codebook,cfg);
names = {'scene','cpi','users','method_index','user_id','last_capture_s','last_available_s', ...
    'decision_s','execute_s','usable_csi','blocked','before_net_se','predicted_net_se', ...
    'link_net_se','delivered_net_se','power_share','rf_beam','group_id','airtime_share','prior_deferrals','late','decision_ms'};
record = zeros(sceneCount*cfg.steps*numel(methods)*sum(userCounts),numel(names));
observations = zeros(sceneCount*cfg.steps*max(userCounts),5);
auditCells = cell(size(methods));
row = 0;
obsRow = 0;
for scene = 1:sceneCount
    [truth,estimates,blocked,arrivals] = sample_scene(cfg,scene,aperture,offsetHz,captureTimes);
    wait = zeros(max(userCounts));
    for k = 1:cfg.steps
        execution = k*cfg.interval_s;
        decision = captureTimes(k)+cfg.decision_after_capture_s;
        nMax = max(userCounts);
        ix = obsRow+(1:nMax);
        observations(ix,:) = [repmat([scene,k],nMax,1),(1:nMax)', ...
            repmat(captureTimes(k),nMax,1),arrivals(1:nMax,k)];
        obsRow = obsRow+nMax;
        for n = reshape(userCounts,1,[])
            [source,capture,available,active] = latest_multiuser_csi(captureTimes(1:k), ...
                arrivals(1:n,1:k),decision,execution,cfg.max_age_s);
            ids = find(active);
            input = complex(zeros(numel(ids),cfg.antenna_count,cfg.tones));
            for j = 1:numel(ids)
                input(j,:,:) = estimates(ids(j),:,:,source(ids(j)));
            end
            payload = 1-n/cfg.resource_units;
            % 按场景和帧轮换运行顺序。计时覆盖控制器计算，仿真信道和离线评分另算。
            order = 1+mod((0:numel(methods)-1)+scene+k,numel(methods));
            for m = order
                before = zeros(n,1);
                predicted = zeros(n,1);
                link = zeros(n,1);
                power = zeros(n,1);
                beams = zeros(n,1);
                group = zeros(n,1);
                airtime = zeros(n,1);
                priorDeferrals = zeros(n,1);
                if methods(m)=="service_scheduler", priorDeferrals = wait(1:n,n); end
                timer = tic;
                if ~isempty(ids)
                    plan = multiuser_precoder(methods(m),input,codebook,payload,cfg.floor_se, ...
                        cfg.outage_cost,cfg.guard_units_per_switch/cfg.resource_units, ...
                        priorDeferrals(ids)>=cfg.max_eligible_deferrals);
                end
                elapsed = toc(timer);
                late = elapsed>execution-decision;
                if ~isempty(ids)
                    before(ids) = plan.initial;
                    predicted(ids) = plan.expected;
                    power(ids) = plan.power;
                    beams(ids) = plan.rfBeams;
                    group(ids) = plan.groups;
                    airtime(ids) = plan.airtime;
                    % 执行时的真值只在选好波束之后用于接收端评分。
                    actual = truth(ids,:,:,k+1);
                    gain = abs(pagemtimes(actual,plan.directions)).^2;
                    link(ids) = multiuser_rates(gain,power(ids),plan.airtime,plan.groups);
                    if k==cfg.steps && n==max(userCounts) && isempty(auditCells{m})
                        auditCells{m} = struct('scene',scene,'cpi',k,'method',methods(m),'ids',ids,'estimate',input, ...
                            'actual',actual,'payload',payload,'plan',plan);
                    end
                end
                delivered = double(~late)*link;
                if methods(m)=="service_scheduler"
                    % 只记按时发出的授权。回看实际信道或接收成功与否，都会让调度器提前知道评分。
                    wait(1:n,n) = (priorDeferrals+1).*(active & (group==0 | late));
                end
                ix = row+(1:n);
                record(ix,:) = [repmat([scene,k,n,m],n,1),(1:n)',capture,available, ...
                    repmat([decision,execution],n,1),active,blocked(1:n,k+1), ...
                    before,predicted,link,delivered,power,beams,group,airtime,priorDeferrals,repmat([late,elapsed*1000],n,1)];
                row = row+n;
            end
        end
    end
end
trials = array2table(record,'VariableNames',names);
trials.method = reshape(methods(trials.method_index),[],1);
trials.alert_before = trials.before_net_se<cfg.floor_se;
trials.alert = trials.predicted_net_se<cfg.floor_se;
trials.outage = trials.delivered_net_se<cfg.floor_se;
assert(row==size(record,1) && obsRow==size(observations,1));
writetable(trials,fullfile(outDir,'trials.csv'));
reports = array2table(observations,'VariableNames',{'scene','cpi','user_id','capture_s','arrival_s'});
reports.dropped = isinf(reports.arrival_s);
reports.arrival_s(reports.dropped) = NaN;
writetable(reports,fullfile(outDir,'pilot_reports.csv'));
audit = [auditCells{:}];
if ~isempty(audit), save(fullfile(outDir,'audit_frame.mat'),'audit','codebook','-v7'); end
summary = summarize_multiuser(trials,cfg,methods,outDir);
cfg.methods = cellstr(methods);
cfg.runtime = version;
cfg.arch = computer('arch');
cfg.csi_model = 'Calibrated reciprocal TDD, eight digital pilot RX chains, independent complex pilot noise per antenna and subband';
cfg.tx_model = 'At most one RF chain per served user, 16 constant-modulus RF beams, per-tone digital mixing for hybrid methods';
cfg.rate_unit = 'net bit/s/Hz, including orthogonal pilots; delivered also zeros host-late decisions';
cfg.time_basis = 'latest eligible capture used at decision; host solver wall time only; late decisions mute all streams';
cfg.source_snapshot = struct();
sourceDir = fileparts(mfilename('fullpath'));
files = {'run_multiuser','multiuser_precoder','multiuser_rates','latest_multiuser_csi', ...
    'isac_road_channel','summarize_multiuser','save_isac_figure'};
for j = 1:numel(files)
    cfg.source_snapshot.(files{j}) = fileread(fullfile(sourceDir,[files{j},'.m']));
end
fid = fopen(fullfile(outDir,'run_info.json'),'w');
if fid<0, error('ISAC:Output','无法写入运行记录。'); end
closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(cfg,'PrettyPrint',true));
end

function [truth,estimates,blocked,arrival] = sample_scene(cfg,scene,aperture,f,capture)
% 全部策略共用道路、遮挡物和导频噪声。每个场景独立取种子，改变用户负载时复用同一批轨迹。
base = cfg.seed+3*(scene-1);
road = RandStream('mt19937ar','Seed',base);
noise = RandStream('mt19937ar','Seed',base+1);
reports = RandStream('mt19937ar','Seed',base+2);
n = cfg.antenna_count;
x = 24+21*rand(road,n,1);
y = -7+15*rand(road,n,1);
y(1) = -5+6*rand(road);
y(2) = y(1)+2+8*rand(road);
position = [x,y];
velocity = -3+6*rand(road,n,2);
bx = 11+10*rand(road);
blocker = [bx,bx*mean(y(1:2)./x(1:2))-2+4*rand(road)];
blockVelocity = [-1+2*rand(road),-4+8*rand(road)];
phase = -pi+2*pi*rand(road,n,1);
truth = complex(zeros(n,numel(aperture),numel(f),cfg.steps+1));
blocked = false(n,cfg.steps+1);
for k = 1:cfg.steps+1
    t = (k-1)*cfg.interval_s;
    [truth(:,:,:,k),blocked(:,k)] = isac_road_channel(position+t*velocity,blocker+t*blockVelocity,phase,f,aperture);
end
shape = [n,numel(aperture),numel(f),cfg.steps];
estimates = truth(:,:,:,1:cfg.steps) + (randn(noise,shape)+1i*randn(noise,shape))/sqrt(2*cfg.pilot_energy_over_noise);
drop = rand(reports,n,cfg.steps)<cfg.drop_prob;
slow = rand(reports,n,cfg.steps)<cfg.slow_if_received_prob;
arrival = capture + cfg.arrival_fast_s + slow*(cfg.arrival_slow_s-cfg.arrival_fast_s);
arrival(drop) = inf;
end

function warm_up(methods,codebook,cfg)
% 单独预热 MATLAB 的即时编译。预热数据独立生成，不计入任何策略的结果。
stream = RandStream('mt19937ar','Seed',731);
for n = [1 2 max(cfg.userCounts)]
    shape = [n,cfg.antenna_count,cfg.tones];
    H = randn(stream,shape)+1i*randn(stream,shape);
    for m = methods
        multiuser_precoder(m,H,codebook,1-n/cfg.resource_units,cfg.floor_se,cfg.outage_cost,cfg.guard_units_per_switch/cfg.resource_units);
    end
end
end
