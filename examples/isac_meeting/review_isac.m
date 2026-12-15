function r = review_isac()
% 轻量复核截图中的四组汇总。完整工程里的 run_isac 仍可查逐帧记录。
root = fullfile(fileparts(mfilename("fullpath")),"results");
getTable = @(name)readtable(fullfile(root,name+".csv"),"Delimiter",",", ...
    "TextType","string","VariableNamingRule","preserve","ReadVariableNames",true,"NumHeaderLines",0);
% 按物理后端和接收前端区分八次运行，不合并 NumPy 的两次测量。
r.parts = getTable("driving/kernel/timing");
s = getTable("driving/kernel/summary");
assert(isequal(s.method,r.parts.method) && numel(unique(s.method))==8);
r.parts.pct = s.pct; r.parts.late = s.late;
verifyBands(s,getTable("driving/kernel/bands"));
% 一人一站。检验真实中断和预报、失去、挽回三列能否互相推出。
r.link_belief = getTable("link_belief/summary");
s = r.link_belief; b = getTable("link_belief/bands");
assert(height(s)==8 && all(s.params==28514924) && height(b)==32);
assert(isequal(s.method,b.method(b.band==200)) && isequal(s.miss,b.miss(b.band==200)));
assert(all(b.miss==b.predicted+b.lost-b.gained & abs(b.pct-100*b.miss./b.tests)<1e-8));
p = getTable("link_belief/pairs");
r.sharedEffect = p(p.fixed=="wide" & p.before=="independent" & p.after=="shared" & p.quantity=="out_200",:);
z = r.sharedEffect;
assert(height(z)==1 && abs(z.difference-(s.pct(s.method=="wide_shared")-s.pct(s.method=="wide_independent")))<1e-8);
assert(z.lower<0 && z.upper>0);
% 按批次比较已到报告、实际副本费用和真实达标情况。
r.routing = audit_isac();
for split = ["primary","additional"]
    key = "shared_delivery/"+split+"/";
    verifyBands(getTable(key+"summary"),getTable(key+"bands"));
end
% 这是离线事后选择的代价，不计入在线调度排名。
c = getTable("preservation/summary");
assert(height(c)==8 && isequal(c.rule,repmat(["wide_only";"all_bands";"windows";"frames"],2,1)));
assert(isequal(c.domain,[repmat("one",4,1);repmat("two",4,1)]));
assert(all(c.tests==28672 & c.target==2575 & c.protected_gain<=c.best_gain));
assert(all((c.minimum<0)==(c.goal_possible==0) & (c.best_gain>=c.target)==(c.goal_possible>0)));
old = r.routing.summary.original_miss(1);
assert(all(abs(c.zero_pct-100*(old-c.protected_gain)./c.tests)<1e-8));
assert(all(abs(c.any_pct-100*(old-c.best_gain)./c.tests)<1e-8));
r.choices = c;
end

function verifyBands(s,b)
assert(height(b)==4*height(s) && all(b.miss==b.air+b.quota+b.late_loss));
assert(all(abs(b.pct-100*b.miss./(8*b.frames))<1e-8 & b.miss==b.assigned+b.skipped));
for k=1:height(s)
    rows=sortrows(b(b.method==s.method(k),:),"band");
    assert(isequal(rows.band,[0;50;100;200]) && isequal(rows.frames,[12;4;4;4]*s.roads(k)));
    assert(rows.miss(1)==sum(rows.miss(2:4)) && s.miss(k)==rows.miss(4));
    assert(s.late(k)==sum(rows.late(2:4)) && abs(s.peak(k)-max(rows.peak(2:4)))<1e-7);
    assert(abs(s.total(k)-mean(rows.total(2:4)))<1e-7 && abs(s.reserved(k)-mean(rows.reserved(2:4)))<1e-7);
end
end
