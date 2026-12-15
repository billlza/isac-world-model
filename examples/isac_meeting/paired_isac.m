function r = paired_isac(show,file)
% 固定 200 MHz 候选规则。每一行是同一路的两次独立计时运行。
% 输入两批各 128 路的归档记录。汇总后与逐人得失核对，不重新训练。
if nargin<1, show=true; end
if nargin<2, file=""; end
assert(islogical(show) && isscalar(show) && isscalar(string(file)));
root=fullfile(fileparts(mfilename("fullpath")),"results","candidate");
r=struct;
for key=["primary","additional"]
    t=readtable(fullfile(root,key,"paired.csv"),"Delimiter",",","VariableNamingRule","preserve");
    d=jsondecode(fileread(fullfile(root,key,"summary.json")));
    assert(d.roads==128 && height(t)==128 && numel(unique(t.road))==128 && d.wide_tests==4096);
    assert(all(t.guarded_miss-t.roster_miss==t.saved-t.lost));
    assert(all(t.guarded_all_miss-t.roster_all_miss==t.all_saved-t.all_lost));
    assert(all(t.guarded_A+t.guarded_B-t.roster_A-t.roster_B==t.windows_saved-t.windows_lost));
    assert(d.saved==sum(t.saved) && d.lost==sum(t.lost));
    assert(d.saved==sum(d.saved_by_user) && d.lost==sum(d.lost_by_user));
    for arm=["guarded","roster"]
        stats=d.(arm);
        for col=["total","weak","reserved"]
            assert(abs(mean(t.(arm+"_"+col))-stats.(col))<1e-8);
        end
        for col=["miss","all_miss","A","B","late","backup","executed","adjusted"]
            assert(sum(t.(arm+"_"+col))==stats.(col));
        end
        assert(abs(stats.pct-100*stats.miss/d.wide_tests)<1e-9);
        assert(abs(max(t.(arm+"_peak_ms"))-stats.peak_ms)<1e-8);
        assert(all((t.(arm+"_peak_ms")>50)==(t.(arm+"_late")>0)));
    end
    assert(abs(d.change_pp-(d.roster.pct-d.guarded.pct))<1e-10);
    r.(key)=d;
end
if ~show && strlength(file)==0, return; end
data=[r.primary r.additional];
font="PingFang SC";fonts=string(listfonts);
if ~ismember(font,fonts),font="Noto Sans CJK SC";end
if ~ismember(font,fonts),font=get(groot,"DefaultAxesFontName");end
ink=[.05 .15 .22];muted=[.26 .35 .42];green=[0 .40 .34];orange=[.73 .27 .06];
light=[.78 .84 .87];pale=[.935 .965 .965];
f=figure("Visible","off","Color","white","Position",[30 30 1500 910], ...
    "Name","双站名单改选与原案对照","NumberTitle","off");
ax=axes(f,"Position",[0 0 1 1],"Visible","off","XLim",[0 1],"YLim",[0 1]);hold(ax,"on");
label=@(x,y,t,sz,c,w,align)text(ax,x,y,t,"FontName",font,"Color",c,"FontSize",sz, ...
    "Interpreter","none","HorizontalAlignment",align,"VerticalAlignment","middle","FontWeight",w);
titleAt=@(x,y,t,sz,c)label(x,y,t,sz,c,"bold","left");
note=@(x,y,t,sz,c)label(x,y,t,sz,c,"normal","left");
right=@(x,y,t,sz,c)label(x,y,t,sz,c,"bold","right");
barAt=@(x,y,w,h,c)rectangle(ax,"Position",[x y max(w,1e-8) h],"EdgeColor","none","FaceColor",c);
rule=@(x,y,a,b)line(ax,[x a],[y b],"Color",light,"LineWidth",1);
titleAt(.04,.94,"把漏排的人补进来，有多少人真正达标？",22,ink);
right(.96,.938,"四基站  /  八用户  /  双站协作",13,muted);
note(.04,.884,"两批已见合成道路各取前 128 条。原案与改选方案各自运行，每批有 4,096 次宽带用户判定。",12,muted);
rule(.04,.844,.96,.844);
names=["原批","追加批"];
scale=.118/max([1;data(1).saved_by_user;data(2).saved_by_user;data(1).lost_by_user;data(2).lost_by_user]);
for j=1:2
    x=.04+.48*(j-1);d=data(j);a=d.guarded;b=d.roster;
    titleAt(x,.798,names(j)+"   /   200 MHz 中断率",14,ink);
    right(x+.435,.798,compose("净挽回 %d 人次",d.saved-d.lost),13,green);
    titleAt(x,.735,compose("%.3f%%  →  %.3f%%",a.pct,b.pct),21,green);
    right(x+.435,.735,compose("%d 次  →  %d 次",a.miss,b.miss),12,ink);
    ci=d.exploratory_road_bootstrap_95_pp;
    note(x,.678,compose("差值 %+.3f 个百分点    95%% 探索区间 [%.3f, %.3f]",d.change_pp,ci(1),ci(2)),11,muted);
    barAt(x,.609,.436,.045,pale);
    titleAt(x+.009,.631,compose("失去 %d 次",d.lost),11.5,orange);
    right(x+.426,.631,compose("挽回 %d 次",d.saved),11.5,green);
    for u=1:8
        y=.578-.033*(u-1);lost=d.lost_by_user(u);saved=d.saved_by_user(u);
        label(x+.218,y,compose("用户 %d",u),10.7,ink,"normal","center");
        right(x+.165,y,string(lost),11,orange);
        titleAt(x+.271,y,string(saved),11,green);
        if lost>0,barAt(x+.145-lost*scale,y-.0065,lost*scale,.013,orange);end
        if saved>0,barAt(x+.291,y-.0065,saved*scale,.013,green);end
    end
    rule(x,.314,x+.436,.314);
    labels=["总吞吐 / Mbps","最弱用户 / Mbps","站间传送 / Mbps","租户 A、B 违约窗口","最慢帧 / ms（迟交帧）"];
    values=[compose("%.2f   →   %.2f",a.total,b.total),compose("%.2f   →   %.2f",a.weak,b.weak), ...
        compose("%.2f   →   %.2f",a.reserved,b.reserved),compose("%d、%d   →   %d、%d",a.A,a.B,b.A,b.B), ...
        compose("%.3f (%d)   →   %.3f (%d)",a.peak_ms,a.late,b.peak_ms,b.late)];
    for k=1:5
        y=.282-(k-1)*.039;
        note(x,y,labels(k),11.2,muted);right(x+.435,y,values(k),11.5,ink);
    end
end
rule(.498,.108,.498,.814);rule(.04,.09,.96,.09);
note(.04,.046,"箭头从原双站方案指向名单改选。上图按 300 Mbps 判定，底表覆盖三档带宽。按道路配对重抽 5,000 次。样本不能代表未见道路。",11,muted);
if strlength(file)>0,exportgraphics(f,file,"Resolution",140,"BackgroundColor","white","Padding",18);end
if show,f.Visible="on";r.figure=f;else,close(f);end
end
