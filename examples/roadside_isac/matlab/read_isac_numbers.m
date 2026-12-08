function values = read_isac_numbers(path, headerLines)
% 每行单独按逗号拆开，避免缺一个数时把下一行的数补进来。
fid = fopen(path,'rt');
if fid < 0, error('ISAC:Open','无法读取 %s。',path); end
closer = onCleanup(@() fclose(fid));
for row = 1:headerLines
    if ~ischar(fgetl(fid)), error('ISAC:Header','%s 的表头不完整。',path); end
end
data = textscan(fid,'%s','Delimiter','\n','Whitespace','');
lines = data{1};
if isempty(lines), error('ISAC:Empty','%s 没有数据行。',path); end
width = numel(strfind(lines{1},',')) + 1;
values = zeros(numel(lines),width);
for row = 1:numel(lines)
    fields = strsplit(strtrim(lines{row}),',','CollapseDelimiters',false);
    numbers = str2double(fields);
    if numel(numbers) ~= width || ~isreal(numbers) || any(~isfinite(numbers))
        error('ISAC:InvalidRow','%s 第 %d 行的数值或列数有误。',path,headerLines+row);
    end
    values(row,:) = numbers;
end
end
