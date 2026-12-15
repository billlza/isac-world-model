function report=meeting_isac(show,file)
% 组会放一页。仅从归档结果表取数，无需模型、动态库或 Python。
% meeting_isac 打开图。s=meeting_isac(false) 只核对并返回表。s=meeting_isac(false,"meeting.png") 导出。
% 语言试验与新调度试验分开计分。用户增减按同一条路、同一帧、同一个用户来算。
if nargin<1,show=true;end
if nargin<2,file="";end
file=string(file);assert(islogical(show) && isscalar(show) && isscalar(file));
base=fullfile(fileparts(mfilename("fullpath")),"results");
read=@(name)readtable(fullfile(base,name+".csv"),"Delimiter",",","TextType","string",...
    "VariableNamingRule","preserve","ReadVariableNames",true,"NumHeaderLines",0);
% 两次 NumPy 各自跑完整批道路。只改仿真，筛选已到导频仍由 NumPy 实现。
k="driving/kernel/";clock=read(k+"timing");summary=read(k+"summary");pairs=read(k+"paired");
names=["numpy_A";"numpy_B";"cpp_air";"rust_air"];
t=ordered(clock,names);s=ordered(summary,names);
assert(isequal(t.physical,["numpy";"numpy";"cpp";"rust"]) && all(t.frontend=="numpy"));
assert(all(s.roads==896 & s.miss==s.air+s.quota+s.late_loss) && height(pairs)==250);
assert(all(abs(t.sim_ms-t.capture_ms-t.air_ms)<1e-9) && all(abs(s.pct-100*s.miss/28672)<1e-9));
values=[t.sim_ms t.submit_ms s.pct];
a=[mean(values(1:2,:),1);values(3:4,:)];delta=zeros(2,3);
keys=["sim_ms" "submit_ms" "outage"];
for i=1:2
    for j=1:3
        part=pairs(pairs.effect==names(i+2) & pairs.quantity==keys(j),:);
        assert(height(part)==1 && part.groups==112 && part.resamples==5000 && part.tests==250);
        assert(abs(part.change-(a(i+1,j)-a(1,j)))<1e-9 && part.lower<=part.change && part.change<=part.upper);
        if j==1
            assert(part.upper<0);
        else
            assert(part.lower<0 && part.upper>0);
        end
        if j==3,delta(i,:)=[part.change part.lower part.upper];end
    end
end
% 比较两份四帧、扩大搜索的单站方案与受容量限制的协作方案。额外道路单列。
ledger=read("ledger/summary");
main=ledger(ledger.split=="primary",:);
prior=ordered(main(main.experiment=="matched",:),["current_original";"aligned_original"]);
original=ordered(main(main.experiment=="normalized",:),"current_original");
assert(isequal(original(:,2:end),prior(1,2:end)));
assert(isequal(prior.phase,["normalized";"matched"]) && all(prior.wide_trials==28672));
one=ordered(read("link_belief/summary"),"wide_shared");
two="shared_delivery/primary/";more="shared_delivery/additional/";
joint=ordered(read(two+"summary"),"guarded");extra=ordered(read(more+"summary"),"guarded");
assert(one.params==28514924 && joint.roads==896 && extra.roads==1024);
assert(joint.regress==0 && extra.regress==0 && joint.strict==0 && extra.strict==0);
assert(joint.late==0 && extra.late==0 && max(joint.peak,extra.peak)<=50);
outage=[prior.out_200;one.pct;joint.pct];
miss=[prior.wide_miss;one.miss;joint.miss];
assert(all(abs(outage-100*miss/28672)<1e-9) && abs(extra.pct-100*extra.miss/32768)<1e-9);
labels=["原四帧";compose("四帧恢复相位，超时 %d 帧",prior.late(2));"单站共享场景";"双站预送加增补"];
service=table(labels,miss,outage,[prior.sum_mbps;one.total;joint.total],[prior.weak_mbps;one.weak;joint.weak],...
    [prior.tenant_A_pct;one.A;joint.A],[prior.tenant_B_pct;one.B;joint.B],...
    VariableNames=["policy","miss","pct","total","weak","A","B"]);
% 交叉核对结构化的变化记录，避免把净增益误报成所有人、每次都得到了保护。
byUser=read(two+"users");wide=read(two+"wide");
use=@(z)z.method=="guarded" & z.reference=="current_original";
people=sortrows(byUser(use(byUser) & byUser.band==200 & byUser.user>0,:),"user");
after=sortrows(wide(wide.method=="guarded",:),"user");
assert(isequal(people.user,after.user,(1:8)') && all(people.tests==3584 & after.n==3584));
before=after.miss-people.lost+people.recovered;
assert(all(people.recovered<=before & people.lost<=3584-before & people.lost>=0 & people.recovered>=0));
assert(all(before>after.miss) && sum(before)==miss(1) && sum(after.miss)==miss(4) && abs(max(after.miss)*100/3584-joint.worst)<1e-9);
assert(sum(people.lost)==joint.lost && sum(people.recovered)==joint.regained);
users=table(after.user,before,after.miss,people.lost,people.recovered,...
    VariableNames=["user","original_miss","joint_miss","lost","recovered"]);
windows=read(two+"windows");windows=sortrows(windows(use(windows),:),"tenant");
assert(isequal(windows.tenant,["A";"B"]) && all(windows.windows==896*9));
assert(all(windows.original+windows.newly_failed-windows.regained==windows.new));
assert(all(abs(100*windows.new./windows.windows-[joint.A;joint.B])<1e-8));
assert(all(abs(100*windows.original./windows.windows-[service.A(1);service.B(1)])<1e-8));
scheme=["NumPy";"C++";"Rust"];
kernels=table(scheme,a(:,1),a(:,2),a(:,3),VariableNames=["backend","sim_ms","submit_ms","outage_pct"]);
ci=table(scheme(2:3),delta(:,1),delta(:,2),delta(:,3),VariableNames=["backend","change_pp","lower_pp","upper_pp"]);
report=struct("kernel",kernels,"intervals",ci,"kernelRuns",s,"service",service,"users",users,...
    "windows",windows,"primary",joint,"additional",extra);
if ~show && strlength(file)==0,return;end
makePlot();
    function makePlot()
        font="PingFang SC";
        fonts=string(listfonts);
        if ~ismember(font,fonts),font="Noto Sans CJK SC";end
        if ~ismember(font,fonts),font=get(groot,"DefaultAxesFontName");end
        dark=[.037 .135 .209];grey=[.272 .359 .429];blue=[.126 .328 .656];
        teal=[0 .415 .362];amber=[.735 .277 .052];soft=[.922 .959 .961];edge=[.78 .83 .86];
        fig=figure("Visible","off","Color","white","Position",[30 30 1570 1000],...
            "Name","信道、协作和每名用户的实收","NumberTitle","off");
        ax=axes(fig,"Position",[0 0 1 1],"XLim",[0 1],"YLim",[0 1],"Visible","off");hold(ax,"on");
        box=@(x,y,w,h,c)rectangle(ax,"Position",[x y w h],"EdgeColor","none","FaceColor",c);
        rule=@(x,y,x2,y2,c)line(ax,[x x2],[y y2],"Color",c,"LineWidth",.8);
        lineText=@(x,y,str,sz,c,align,weight)text(ax,x,y,str,"FontName",font,"Interpreter","none",...
            "FontSize",sz,"Color",c,"FontWeight",weight,"HorizontalAlignment",align,"VerticalAlignment","middle");
        left=@(x,y,str,sz,c)lineText(x,y,str,sz,c,"left","normal");
        bold=@(x,y,str,sz,c)lineText(x,y,str,sz,c,"left","bold");
        right=@(x,y,str,sz,c)lineText(x,y,str,sz,c,"right","bold");
        bold(.033,.951,"把信道算快了，用户就能少中断吗？",23,dark);
        right(.967,.947,"四站八用户    /    896 条合成道路    /    200 MHz",13,grey);
        left(.034,.901,"200 MHz 下，每人每帧净交付低于 300 Mbps 记一次中断。每站两条射频链。三档带宽的时限均为 50 ms。",12,grey);
        rule(.033,.863,.967,.863,edge);
        bold(.034,.818,"固定一套双站调度，只替换仿真端",16,dark);
        bold(.505,.818,"另行比较调度和发射条件",16,dark);
        left(.034,.771,"仿真均值，毫秒",11,grey);
        right(.362,.771,"提交均值，毫秒",11,grey);
        right(.452,.771,"中断率",11,grey);
        colors=[grey;blue;teal];
        for row=1:3
            y=.72-.053*(row-1);tint=colors(row,:);
            bold(.034,y,scheme(row),12,tint);
            box(.101,y-.009,.114*a(row,1)/max(a(:,1)),.018,tint);
            right(.267,y,compose("%.3f",a(row,1)),11.7,tint);
            right(.362,y,compose("%.3f",a(row,2)),11.7,dark);
            right(.452,y,compose("%.3f%%",a(row,3)),11.7,dark);
        end
        left(.034,.552,"与两次 NumPy 均值相比，提交时间和中断率之差的 95% 同时区间均跨零。",10.7,grey);
        left(.034,.514,compose("单换仿真端，C++ 迟交 %d 帧，Rust 迟交 %d 帧。",s.late(3),s.late(4)),10.7,grey);
        rule(.479,.510,.479,.834,edge);
        xx=[.724 .81 .883 .967];
        titles=["中断率","总吞吐","最弱吞吐","A / B 违约"];
        for col=1:4
            right(xx(col),.771,titles(col),10.8,grey);
        end
        cc=[grey;grey;blue;teal];
        for row=1:4
            y=.72-.0445*(row-1);tint=cc(row,:);
            bold(.505,y,service.policy(row),11.4,tint);
            right(xx(1),y,compose("%.3f%%",service.pct(row)),11.5,tint);
            right(xx(2),y,compose("%.1f",service.total(row)),11.5,dark);
            right(xx(3),y,compose("%.1f",service.weak(row)),11.5,dark);
            right(xx(4),y,compose("%.2f / %.2f",service.A(row),service.B(row)),11.2,dark);
        end
        left(.505,.538,"吞吐按三档带宽统计，单位 Mbps。A、B 违约率单位为 %。",10.7,grey);
        left(.505,.505,"双站同流需要相位参考和业务副本，按 10 Gbit/s 共享线路计费。",10.7,grey);
        rule(.033,.475,.967,.475,edge);
        bold(.034,.433,"双站与原四帧相比，每个人失去和挽回了多少次达标？",15.4,dark);
        right(.965,.433,compose("原路每人 3,584 次    /    全体净挽回 %d 次",joint.regained-joint.lost),12.4,teal);
        left(.034,.384,"原来达标，后来中断",11.6,amber);
        left(.267,.384,"原来中断，后来达标",11.6,teal);
        x0=.216;scale=.000341;
        rule(x0,.10,x0,.359,edge);
        for id=1:8
            y=.342-(id-1)*.032;
            right(x0-.006,y,compose("%d",users.lost(id)),10.8,amber);
            bold(x0+.006,y,compose("%d",users.recovered(id)),10.8,teal);
            box(x0-.038-users.lost(id)*scale,y-.007,users.lost(id)*scale,.014,amber);
            box(x0+.038,y-.007,users.recovered(id)*scale,.014,teal);
            c=grey;if id==5,c=dark;end
            bold(.032,y,compose("用户 %d",id),10.9,c);
        end
        box(.548,.105,.421,.28,soft);
        bold(.565,.348,compose("用户 5 从 %d 次中断降到 %d 次",before(5),after.miss(5)),14.3,dark);
        left(.565,.3,compose("挽回 %d 次，也失去 %d 次。",users.recovered(5),users.lost(5)),12,dark);
        left(.565,.251,compose("八人挽回 %d 次，失去 %d 次。",joint.regained,joint.lost),12,dark);
        left(.565,.202,compose("两家租户仍新增 %d 个违约窗口。",sum(windows.newly_failed)),12,dark);
        bold(.565,.147,"每个人的中断率都降了，仍会失去原来达标的机会。",12.1,teal);
        rule(.033,.077,.967,.077,edge);
        left(.034,.039,compose("同一协作候选另跑 1,024 条路，中断率 %.3f%%。两批 23,040 帧最慢 %.3f ms。仿真时限与净速率不能用来推算事故概率。",...
            extra.pct,max(joint.peak,extra.peak)),11.2,grey);
        if strlength(file)>0,exportgraphics(fig,file,"BackgroundColor","white","Resolution",140,"Padding",18);end
        if show,fig.Visible="on";report.figure=fig;else,close(fig);end
    end
end

function part=ordered(input,keys)
% 每一种都要恰好有一行，禁止拿某条重复的记录替另一条。
keys=string(keys(:));keep=ismember(input.method,keys);
part=input(keep,:);[found,order]=ismember(keys,part.method);
assert(height(part)==numel(keys) && all(found) && numel(unique(part.method))==height(part));
part=part(order,:);
end
