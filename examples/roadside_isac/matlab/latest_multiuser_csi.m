function [index,capture,available,active] = latest_multiuser_csi(captureTimes,arrivalTimes,decision,execution,maxAge)
% 先筛已经送达的报告，再按采集时刻取最新一份。晚到的旧报告不能覆盖新观测。
% 索引 0 表示还没收到报告。已经过期的报告保留时间戳，方便事后追查停发原因。
n = size(arrivalTimes,1);
assert(isrow(captureTimes) && numel(captureTimes)==size(arrivalTimes,2) && ...
    all(isfinite(captureTimes)) && all(isfinite([decision,execution,maxAge])) && ...
    execution>=decision && maxAge>=0 && all(arrivalTimes>=captureTimes,'all'), ...
    'ISAC:ReportTiming','采集、送达、决策和执行时刻需要满足物理先后关系。');
valid = arrivalTimes<=decision & captureTimes<=decision;
times = repmat(captureTimes,n,1);
times(~valid) = -inf;
[capture,index] = max(times,[],2);
found = isfinite(capture);
available = nan(n,1);
users = find(found);
available(users) = arrivalTimes(sub2ind(size(arrivalTimes),users,index(users)));
capture(~found) = NaN;
index(~found) = 0;
active = found & (execution-capture<=maxAge+8*eps(max(1,execution)));
end
