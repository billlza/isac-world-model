# 组会用一张图讲清楚信道、调度与用户实收

解压后，在 MATLAB 里把当前文件夹切到包含 [meeting_isac.m](meeting_isac.m) 的目录。保留旁边的 `results` 文件夹。在 GitHub Actions 的 isac-meeting 产物中可以直接打开 meeting.png。

```matlab
s = meeting_isac;
disp(s.kernel)
disp(s.intervals)
disp(s.service)
disp(s.users)
disp(s.windows)
```

如果只想核对数字，运行 `s = meeting_isac(false);`。要导出一张新图，运行 `meeting_isac(false,"my_meeting.png");`。这份入口只读取十张 CSV，在 MATLAB R2026b 上验证，独立运行不需要 Python 和原生动态库。两批道路都用于过方法开发，追加批用于复核，不能当作未见道路泛化结果。完整的训练、逐帧复算和公式保留在原工程。

## 一分钟开场

> 我们从同一批 896 条合成道路出发，想知道把信道算快，车上的用户能不能多收到数据。左上角的实验固定了同一套双站调度，只改变信道仿真的实现。NumPy 每帧约 0.62 毫秒，换成 C++ 或 Rust 后约 0.17 毫秒。仿真快了约 3.6 倍，但交回调度结果仍需要约 20.6 毫秒，几组的中断率也很接近。
>
> 右上角是另一次实验。每名用户只允许一个站给他发数据，扩大搜索、把可能的遮挡情况一起算进去，200 MHz 中断率为 25.17%。允许两站相干发同一份数据，先预送、再看还有没有时间多排一个人，得到 16.02%。两站需要共同相位参考和一条能及时送达副本的共享线路。
>
> 下面是每个人的得失。拿用户 5 来说，原来中断的 714 次被救回来了，但也有 224 次原来是达标的，现在丢了。所以，这几组实验已经说明仿真可以算得更快，也找到了有条件低于两成的方案。我们还要处理的是怎样保住原本能收到的服务。

## 三个容易被追问的地方

- **中断怎么判。** 每名用户每帧净交付低于 1.5 bit/s/Hz，200 MHz 对应 300 Mbps。原路四个宽带帧乘八人再乘 896 条路，共 28,672 次。另两档为 50 和 100 MHz。总吞吐、逐路最弱吞吐和租户四帧窗口按三档统计。过了 50 ms 的帧交付清零。
- **换语言后，中断率真的有差别吗。** `s.intervals` 的单位是百分点，给出只换仿真端相对两次 NumPy 均值的差和 95% 同时区间。C++ 和 Rust 的区间都跨过零。不同实验的模型轮数、计时方式和传送条件不同，不能把右边的收益算给左边的语言替换。
- **为什么保留原算法。** 两站方案需要相位同步和 10 Gbit/s 共享线路模型。原路相对四帧挽回 5,673 次、失去 1,957 次，新增 94 个租户违约窗口。两批 23,040 帧中这份候选没有迟交，追加路有 4 帧使用备用。不能由此担保其他环境或以后每帧的时间，更不能把这个比例换算为事故概率。

## 对照到原表

[仿真与提交用时](results/driving/kernel/timing.csv)、[语言组实收](results/driving/kernel/summary.csv)、[成对区间](results/driving/kernel/paired.csv)用于左上角。[两份原四帧](results/ledger/summary.csv)、[单站共享场景](results/link_belief/summary.csv)、[双站原路](results/shared_delivery/primary/summary.csv)、[追加路](results/shared_delivery/additional/summary.csv)用于右上角。下半张核对[逐人得失](results/shared_delivery/primary/users.csv)、[最终实收](results/shared_delivery/primary/wide.csv)和[违约窗口](results/shared_delivery/primary/windows.csv)。

本图是研究记录。数据来自合成仿真。完整工程内同名文件给出同一组数值。
