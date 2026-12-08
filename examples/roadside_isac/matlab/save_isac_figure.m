function save_isac_figure(fig,stem)
% 按画布原尺寸导出矢量 PDF 和 250 dpi 的 PNG，导出结束后释放图窗。
closer = onCleanup(@() close(fig));
if exist('OCTAVE_VERSION','builtin')
    print(fig,[stem,'.pdf'],'-dpdf');
else
    print(fig,[stem,'.pdf'],'-dpdf','-vector');
end
print(fig,[stem,'.png'],'-dpng','-r250');
end
