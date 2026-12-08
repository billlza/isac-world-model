function p = rf_blockage_prob(model,H,G)
% RF_BLOCKAGE_PROB 根据已完成的观测历史，算下一 CPI 的遮挡概率。
% H 为 N×68，G 为 N×8，输出是 N×1 的概率列向量。
if size(H,2) ~= 68 || ~isequal(size(G),[size(H,1),8])
    error('rf_blockage_prob:shape','Expected 68 history and 8 geometry columns with the same row count.');
end
X = bsxfun(@rdivide,bsxfun(@minus,H,model.history_center),model.history_scale);
hidden = tanh(bsxfun(@plus,X*model.net.W1,model.net.b1));
rep = bsxfun(@plus,hidden*model.net.W2,model.net.b2);
Z = bsxfun(@rdivide,bsxfun(@minus,rep,model.rep_center),model.rep_scale);
eta = model.geometry_coeff(1)+G*model.geometry_coeff(2:end) + model.head(1)+Z*model.head(2:end);
p = 0.5*(1+tanh(eta/2));
end
