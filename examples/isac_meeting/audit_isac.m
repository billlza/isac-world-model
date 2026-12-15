function r = audit_isac()
% 核对两批已见合成道路的归档表。无须模型、训练数据或额外工具箱。
% r = audit_isac() 返回按批次区分的总表、逐人得失、归因、租户窗口与配对区间。
% 个人得失只计 200 MHz。租户窗口覆盖全部带宽。区间来自归档，未重新抽样。
root = fullfile(fileparts(mfilename("fullpath")),"results","shared_delivery");
present = isfile(fullfile(root,["primary","additional"],"baseline_intervals.csv"));
assert(all(present) || ~any(present),"原四帧区间表缺少一个批次。");
a = checkBatch(root,"primary",896,all(present));
b = checkBatch(root,"additional",1024,all(present));
r = struct;
for key = ["summary","users","causes","windows","pairs","baseline"]
    r.(key) = [a.(key); b.(key)];
end
end

function r = checkBatch(root,split,n,withBaseline)
loadTable = @(name) readtable(fullfile(root,split,name+".csv"), ...
    "Delimiter",",","TextType","string","VariableNamingRule","preserve", ...
    "ReadVariableNames",true,"NumHeaderLines",0);
s = loadTable("summary");
u = loadTable("users");
f = loadTable("wide");
w = loadTable("windows");
c = loadTable("checks/who");
methods = ["serial";"horizon";"adaptive";"guarded"];
assert(isequal(sort(s.method),sort(methods)) && all(s.roads==n),"调度方案或道路总数有误。");
tests = 32*n;
counts(s{:,["miss","air","quota","late_loss","late","lost","regained"]});
assert(all(s.miss==s.air+s.quota+s.late_loss & s.miss<=tests),"中断归因与总数不符。");
assert(all((s.peak>50)==(s.late>0) & s.peak>0 & s.late<=12*n),"迟交帧与峰值不符。");
near(s.pct,100*s.miss/tests);
g = s(s.method=="guarded",:);

% 用户 0 是合计。按编号重排后再核对，防止缺行、重复或错位。
compare = @(t) t.reference=="current_original" & t.method=="guarded";
u = sortrows(u(compare(u) & u.band==200,:),"user");
c = sortrows(c(c.comparison=="current_original" & c.band==200,:),"user");
f = sortrows(f(f.method=="guarded",:),"user");
assert(isequal(u.user,c.user,(0:8)') && isequal(f.user,(1:8)') && all(c.split==split), ...
    "用户编号或道路批次有误。");
checkTotals(u{:,["tests","lost","recovered","now_missing","now_below","earlier_missing","earlier_below"]});
reasons = ["unscheduled","weak_air","quota","deadline"];
checkTotals(c{:,["tests","lost","regained",reasons]});
assert(isequal(c.tests,u.tests,[tests;repmat(4*n,8,1)]) && ...
    isequal(u.lost,c.lost) && isequal(u.recovered,c.regained),"两份逐人得失不符。");
assert(all(u.lost==u.now_missing+u.now_below & u.recovered==u.earlier_missing+u.earlier_below), ...
    "零交付与低于门限的计数不符。");
assert(all(sum(c{:,reasons},2)==c.lost) && g.lost==c.lost(1) && g.regained==c.regained(1), ...
    "未排、空口不足、额度不足、迟交的合计与新增失利不符。");
% 归因只统计原来达标、后来失利的子集。wide 的空口不足还包含原来就中断的情况。
counts(f{:,["n","miss","air","below"]});
assert(all(f.n==4*n & f.miss<=f.n & f.below<=f.miss & f.air<=f.miss) && ...
    sum(f.miss)==g.miss && sum(f.air)==g.air,"逐人中断与总表不符。");
near(100*max(f.miss)/(4*n),g.worst);
r.causes = [table(split,VariableNames="split"),c(1,["lost",reasons])];
c = c(2:end,:);
assert(all(c.unscheduled+c.weak_air<=f.air & c.quota+c.deadline<=f.miss-f.air) && ...
    sum(c.quota)<=g.quota && sum(c.deadline)<=g.late_loss,"新增失利超过对应的全部中断。");
old = f.miss-c.lost+c.regained;
assert(all(c.lost<=f.miss & c.regained<=f.n-f.miss),"发生了不可能的达标状态变化。");
r.users = table(repmat(split,8,1),f.user,f.n,old,f.miss,100*old./f.n,100*f.miss./f.n, ...
    c.lost,c.regained,c.regained-c.lost,VariableNames=["split","user","tests", ...
    "original_miss","joint_miss","original_pct","joint_pct","lost","recovered","net"]);
r.users = [r.users,c(:,reasons)];
r.summary = table(split,n,tests,sum(old),g.miss,100*sum(old)/tests,g.pct, ...
    g.lost,g.regained,g.regained-g.lost,100*(sum(old)-g.miss)/tests,g.late,g.peak, ...
    VariableNames=["split","roads","tests","original_miss","joint_miss","original_pct", ...
    "joint_pct","lost","recovered","net","improvement_pp","late","peak_ms"]);

% 十二帧共有九个重叠的四帧窗口。新增违约和恢复达标要分别保留。
w = sortrows(w(compare(w),:),"tenant");
assert(isequal(w.tenant,["A";"B"]) && all(w.windows==9*n),"租户或窗口数有误。");
counts(w{:,["original","new","newly_failed","regained"]});
assert(all(w.original+w.newly_failed-w.regained==w.new & w.regained<=w.original & ...
    w.newly_failed<=w.windows-w.original),"租户窗口得失不符。");
w.original_pct = 100*w.original./w.windows;
w.joint_pct = 100*w.new./w.windows;
near(w.joint_pct,[g.A;g.B]);
r.windows = [table(repmat(split,2,1),VariableNames="split"), ...
    w(:,["tenant","windows","original","new","newly_failed","regained","original_pct","joint_pct"])];
r.pairs = checkPairs(loadTable("pairs"),s,n,split);
r.baseline = table();
if withBaseline
    r.baseline = checkBaseline(loadTable("baseline_intervals"),r);
end
end

function p = checkPairs(p,s,n,split)
% 四组调度对比的 44 项同时区间。正值表示后者更高，不总是更好。
% 总表只给出主机和完成时间的峰值，不能拿峰值冒充均值来复算这两列。
q = ["out_200","quota_200","total","weak","reserved","used","host","finish","late","A","B"];
before = ["serial","horizon","adaptive","horizon"];
after = ["guarded","adaptive","guarded","guarded"];
assert(height(p)==44 && all(p.critical==p.critical(1) & p.critical>0 & isfinite(p.critical)));
assert(all(p.lower<=p.change & p.change<=p.upper & ismember(p.variable,[0 1])));
near(p.lower+p.upper,2*p.change);
values = [s.pct,100*s.quota/(32*n),s.total,s.weak,s.reserved,s.used,100*s.late/(12*n),s.A,s.B];
check = ~ismember(q,["host","finish"]);
for k = 1:4
    rows = p(p.before==before(k) & p.after==after(k),:);
    assert(isequal(sort(rows.quantity),sort(q(:))),"配对指标缺失或重复。");
    [~,ix] = ismember(q(check),rows.quantity);
    delta = values(s.method==after(k),:)-values(s.method==before(k),:);
    near(rows.change(ix(:)),delta');
end
p = addvars(p,repmat(split,height(p),1),Before=1,NewVariableNames="split");
end

function b = checkBaseline(b,r)
% 从 intervals.csv 的 214 项族筛出 11 行。正值表示中断或违约减少（百分点）。
% lo/hi 为逐项 95% 区间，family_lower 是整个指标族的同时单侧下界。
keys = ["out_200";compose("u%d_out_200",(1:8)');"tenant_A_pct";"tenant_B_pct"];
assert(isequal(sort(b.metric),sort(keys)) && all(b.scope=="shared_delivery" & ...
    b.method=="guarded" & b.against=="current_original" & b.tests==214 & b.higher==0));
[~,ix] = ismember(keys,b.metric);
b = b(ix,:);
near(b.prior,[r.summary.original_pct;r.users.original_pct;r.windows.original_pct]);
near(b.current,[r.summary.joint_pct;r.users.joint_pct;r.windows.joint_pct]);
near(b.benefit,b.prior-b.current);
assert(all(isfinite(b.lo) & isfinite(b.hi) & b.lo<=b.benefit & b.benefit<=b.hi & b.family_lower<=b.benefit & ...
    b.sd>0 & b.variable==1 & b.strict==(b.family_lower>0) & b.pass_point==(b.benefit>=-1e-9)));
critical = (b.benefit-b.family_lower)./b.sd;
near(critical,repmat(critical(1),height(b),1));
b = addvars(b,repmat(r.summary.split,height(b),1),Before=1,NewVariableNames="split");
end

function checkTotals(x)
counts(x);
assert(isequal(x(1,:),sum(x(2:end,:),1)),"八名用户之和与合计行不符。");
end

function counts(x)
assert(all(isfinite(x) & x>=0 & x==fix(x),"all"),"计数必须是非负整数。");
end

function near(a,b)
assert(isequal(size(a),size(b)) && all(abs(a-b)<1e-8,"all"),"比率或配对差值与原表不符。");
end
