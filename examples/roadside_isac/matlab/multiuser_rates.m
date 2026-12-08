function rate = multiuser_rates(gain,power,airtime,groups)
% gain(u,j,f) 是第 j 条单位功率数据流在用户 u、第 f 个子带上的功率增益。
% 同频时先把其他用户的接收功率加到噪声上，逐子带算速率，最后才跨带宽取平均。
users = size(gain,1);
tones = size(gain,3);
received = gain .* reshape(power,1,[],1);
flat = reshape(received,users*users,tones);
signal = flat(1:users+1:users*users,:);
% 只有同一时段里的其他流会产生干扰。airtime 已扣掉导频和切组开销。
cochannel = groups(:)==groups(:).';
interference = reshape(sum(received.*cochannel,2),users,tones)-signal;
rate = airtime(:).*mean(log2(1+signal./(1+max(0,interference))),2);
end
