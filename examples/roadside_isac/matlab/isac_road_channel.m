function [channel,blocked] = isac_road_channel(position,blocker,phase,offsetHz,aperture)
% 第 u 行是发射天线到用户 u 的复信道。行进中的遮挡物可能挡住直达径或墙面反射径。
% 通道幅度沿用双用户数据的归一化，38 m 处波束对准时，畅通直达径的信噪比为 15 dB。
users = size(position,1);
channel = complex(zeros(users,numel(aperture),numel(offsetHz)));
blocked = false(users,1);
amplitude = 38*10^(15/20);
for u = 1:users
    pos = position(u,:);
    mirror = [pos(1),30-pos(2)];
    directLength = norm(pos);
    reflectedLength = norm(mirror);
    hit = mirror*(15/mirror(2));
    blocked(u) = blocks_segment([0,0],pos,blocker);
    reflectedBlocked = blocks_segment([0,0],hit,blocker) || blocks_segment(hit,pos,blocker);
    direct = amplitude/directLength*(1-.9*blocked(u)) * ...
        exp(-1i*pi*aperture(:).'*pos(2)/directLength)/sqrt(numel(aperture));
    reflected = amplitude/reflectedLength*sqrt(.2)*(1-.9*reflectedBlocked) * ...
        exp(-1i*pi*aperture(:).'*mirror(2)/reflectedLength)/sqrt(numel(aperture));
    rotation = exp(1i*phase(u)-2i*pi*(28e9+offsetHz(:))*(reflectedLength-directLength)/299792458);
    channel(u,:,:) = permute(bsxfun(@plus,direct,rotation*reflected),[3,2,1]);
end
end

function blocked = blocks_segment(a,b,center)
v = b-a;
fraction = dot(center-a,v)/dot(v,v);
blocked = fraction>0 && fraction<1 && norm(center-a-fraction*v)<1.25;
end
