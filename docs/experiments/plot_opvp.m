function plot_opvp(outdir)
%PLOT_OPVP Plot archived OPVP v2 perception experiments in MuJoCo.
% Run plot_opvp from this directory with MATLAB R2024b (no toolboxes).
% For these archived inputs, figure values are pooled counts, not estimates
% of independent-trial success. The two protocols are intentionally separate.
% The script reads the adjacent CSV files and writes only to outdir.
src = fileparts(mfilename('fullpath'));
if nargin < 1, outdir = fullfile(src, 'figures'); end
if ~isfolder(outdir), mkdir(outdir); end
C = readtable(fullfile(src,'comparison.csv'),'TextType','string');
A = readtable(fullfile(src,'ablation.csv'),'TextType','string');
assert(height(C)==12 && all(C.paired_scenes==6),'Expected 3 x 4 cells.');
valid_counts(C.visible_correct,C.eligible_frames);
valid_counts(C.distractor_locks,C.event_frames);
assert(height(A)==7 && all(A.visible_frames==962) && ...
    all(A.occluded_frames==324) && all(A.recovery_events==27));
valid_counts(A.visible_correct,A.visible_frames);
valid_counts(A.occluded_false,A.occluded_frames);
valid_counts(A.recovered,A.recovery_events);
p = palette();
for zh = [false true]
    fn = pick_font(zh);
    suffix = choose(zh,'','-zh');
    compare_plot(C,zh,p,fn,fullfile(outdir,['comparison',suffix]));
    ablate_plot(A,zh,p,fn,fullfile(outdir,['ablation',suffix]));
end
end

function compare_plot(C,zh,p,fn,dest)
conditions = ["out_of_view","pan_occlusion","in_place_swap"];
methods = ["opvp_v2","opvp_v2_fov_gate","sam21_small","sam21_3d_filter"];
names = {'OPVP v2','OPVP v2 + FOV gate','SAM 2.1 Small','SAM 2.1 + 3D filter'};
groups = {'Out of view','Pan + occlusion','In-place swap'};
if zh
    names = {'OPVP v2','OPVP v2 + 出画门控','SAM 2.1 Small','SAM 2.1 + 3D 后处理'};
    groups = {'目标出画','横移遮挡','原位替换'};
end
[fig,ax] = canvas(960,842,fn);
cleanup = onCleanup(@()close(fig)); %#ok<NASGU>
heading(ax,p,choose(zh,'Tracking across scene changes','场景变化下的目标跟踪'), ...
    choose(zh,'6 paired scenes per condition','每种工况 6 组配对场景'));
label(ax,36,134,choose(zh,'Method','方法'),22,p.ink,'left',true);
label(ax,318,134,choose(zh,'Correct when visible  ↑','可见帧正确率  ↑'),22,p.teal,'left',true);
label(ax,636,134,choose(zh,'Distractor locks  ↓','事件窗干扰物误跟率  ↓'),22,p.rust,'left',true);
panels = [328,500,590;646,818,924];
for q=1:2
    for t = [0 50 100]
        xx = panels(q,1)+t/100*(panels(q,2)-panels(q,1));
        label(ax,xx,165,sprintf('%d%%',t),17,p.sub,'center',false);
    end
end
for k=1:3
    T = C(C.condition==conditions(k),:);
    assert(height(T)==4 && isscalar(unique(T.eligible_frames)) && ...
        isscalar(unique(T.event_frames)),'Check matched denominators.');
    yy = 204+(k-1)*194;
    fillbox(ax,24,yy-18,912,36,p.tint);
    label(ax,36,yy,char(64+k),20,p.teal,'left',true);
    label(ax,72,yy,groups{k},21,p.ink,'left',true);
    label(ax,319,yy,sprintf(choose(zh,'%d eligible frames','有效可见帧：%d'),T.eligible_frames(1)),19,p.sub,'left',false);
    label(ax,637,yy,sprintf(choose(zh,'%d event frames','事件窗帧数：%d'),T.event_frames(1)),19,p.sub,'left',false);
    for q=1:2
        for xx=linspace(panels(q,1),panels(q,2),3)
            rule(ax,[xx xx],[yy+25 yy+158],p.grid,0.75);
        end
    end
    for j=1:4
        R = T(T.method==methods(j),:);
        assert(height(R)==1,'Each method must appear exactly once.');
        y = yy+40+(j-1)*35;
        label(ax,36,y,names{j},21,p.ink,'left',false);
        rates = 100*[R.visible_correct/R.eligible_frames,R.distractor_locks/R.event_frames];
        for q=1:2
            u=panels(q,1); v=panels(q,2);
            x=u+(v-u)*rates(q)/100;
            col = p.teal;
            if q==2, col=p.rust; end
            rule(ax,[u v],[y y],p.grid,1.1);
            if x>u, rule(ax,[u x],[y y],col,1.45); end
            mark(ax,x,y,col,q==2);
            label(ax,panels(q,3),y,sprintf('%.1f%%',rates(q)),20,p.ink,'right',false);
        end
    end
end
rule(ax,[24 936],[765 765],p.grid,1);
label(ax,36,790,choose(zh,'Same RGB frames and first-frame target masks. Depth and pose inputs vary by method.', ...
    '各方法共用 RGB 序列和首帧目标掩膜；深度与相机位姿的使用因方法而异。'),18,p.sub,'left',false);
label(ax,36,817,choose(zh,'A lock means over half the predicted mask falls on the designated distractor.', ...
    '若预测掩膜中超过一半的像素落在指定干扰物上，该帧计为误跟。'),18,p.sub,'left',false);
export_plot(fig,dest);
end

function ablate_plot(A,zh,p,fn,dest)
keys = ["full","no_occupancy_gate","frozen_memory","no_lcc_or_bank", ...
    "no_chroma_or_size_terms","no_depth_normalization","dino_nn_2d"];
names = {'Full OPVP v2','No 3D occupancy gate','Frozen memory', ...
    'No LCC or memory bank','Chroma & size terms off','No depth normalization','2D DINO NN'};
if zh
    names = {'完整 OPVP v2','移除三维占位门控','冻结记忆写入','移除 LCC 与记忆库', ...
        '禁用色度与尺寸评分项','移除深度归一化','二维 DINO 最近邻'};
end
[fig,ax] = canvas(960,679,fn);
cleanup = onCleanup(@()close(fig)); %#ok<NASGU>
heading(ax,p,choose(zh,'Component ablation and 2D reference','组件消融与二维参考方法'), ...
    choose(zh,'9 scenes  /  4 conditions','9 个场景  /  4 种工况'));
label(ax,36,138,choose(zh,'Configuration','实验配置'),22,p.ink,'left',true);
label(ax,468,138,choose(zh,'Correct when visible  ↑','可见帧正确率  ↑'),22,p.teal,'center',true);
label(ax,721,138,choose(zh,'False locks  ↓','遮挡误确认  ↓'),21,p.rust,'center',true);
label(ax,870,138,choose(zh,'Recovery  ↑','恢复事件  ↑'),21,p.ink,'center',true);
label(ax,468,169,choose(zh,'962 eligible frames','有效可见帧：962'),18,p.sub,'center',false);
label(ax,721,169,choose(zh,'Occluded frames','明确遮挡帧'),17,p.sub,'center',false);
label(ax,870,169,choose(zh,'Events','成功数 / 总数'),17,p.sub,'center',false);
xx = @(v) 318+(v-85)*206/15;
yy = [240,295,350,405,460,515,583];
fillbox(ax,24,yy(1)-23,912,46,p.tint);
for xval=85:5:100
    x=xx(xval);
    rule(ax,[x x],[214 605],p.grid,0.8);
    label(ax,x,199,sprintf('%d%%',xval),17,p.sub,'center',false);
end
full = A(A.variant==keys(1),:);
assert(height(full)==1);
ref=xx(full.visible_correct/full.visible_frames*100);
plot(ax,[ref ref],[214 605],'--','Color',p.teal,'LineWidth',1);
rule(ax,[24 936],[548 548],p.sub,0.8);
for j=1:7
    R=A(A.variant==keys(j),:);
    assert(height(R)==1,'Each variant must appear exactly once.');
    y=yy(j);
    rate=R.visible_correct/R.visible_frames*100;
    assert(rate>=85 && rate<=100,'Value outside the displayed dot-axis range.');
    label(ax,36,y,names{j},21,p.ink,'left',j==1);
    mark(ax,xx(rate),y,p.teal,j==7);
    label(ax,632,y,sprintf('%.1f%%',rate),21,p.ink,'right',j==1);
    label(ax,721,y,sprintf('%d / %d',R.occluded_false,R.occluded_frames),20,p.rust,'center',j==1);
    label(ax,870,y,sprintf('%d / %d',R.recovered,R.recovery_events),20,p.ink,'center',j==1);
end
rule(ax,[24 936],[611 611],p.grid,1);
label(ax,36,635,choose(zh,'Dashed line: full model. The final row is a separate 2D reference, not a removal.', ...
    '虚线为完整配置的可见帧正确率。末行为独立二维参考方法，不是消融项。'),18,p.sub,'left',false);
label(ax,36,660,choose(zh,'Recovery requires two consecutive correct frames after occlusion.', ...
    '遮挡解除后连续两帧正确，计为一次成功恢复。'),18,p.sub,'left',false);
export_plot(fig,dest);
end

function p=palette()
p.ink=[23 49 64]/255;
p.teal=[8 107 98]/255;
p.rust=[161 68 28]/255;
p.sub=[67 89 101]/255;
p.grid=[211 223 225]/255;
p.tint=[235 244 242]/255;
end

function [fig,ax]=canvas(w,h,fn)
fig=figure('Visible','off','Color','w','Units','pixels', ...
    'MenuBar','none','ToolBar','none','Position',[40 40 w h], ...
    'InvertHardcopy','off','PaperUnits','inches');
set(fig,'PaperPositionMode','manual','PaperPosition',[0 0 w/96 h/96], ...
    'PaperSize',[w h]/96);
ax=axes(fig,'Position',[0 0 1 1],'YDir','reverse','Visible','off', ...
    'XLim',[0 w],'YLim',[0 h],'FontName',fn,'NextPlot','add');
end

function heading(ax,p,titleText,counts)
rule(ax,[36 76],[31 31],p.teal,2.6);
s=choose(any(double(titleText)>127),'OPVP v2   /   MuJoCo archive','OPVP v2   /   MuJoCo 历史实验');
label(ax,91,31,s,19,p.teal,'left',true);
label(ax,924,31,counts,19,p.sub,'right',false);
label(ax,35,77,titleText,34,p.ink,'left',true);
rule(ax,[24 936],[108 108],p.ink,1.1);
end

function label(ax,x,y,s,n,col,align,bold)
text(ax,x,y,s,'Units','data','Interpreter','none','FontName',ax.FontName, ...
    'FontUnits','pixels','FontSize',n,'Color',col,'FontWeight',choose(bold,'normal','bold'), ...
    'HorizontalAlignment',align,'VerticalAlignment','middle','Clipping','off');
end

function rule(ax,xx,yy,col,lw)
line(ax,xx,yy,'Color',col,'LineWidth',lw);
end

function fillbox(ax,x,y,w,h,col)
patch(ax,x+[0 w w 0],y+[0 0 h h],col,'EdgeColor','none');
end

function mark(ax,x,y,col,isSquare)
if isSquare
    fillbox(ax,x-5.3,y-5.3,10.6,10.6,col);
else
    theta=linspace(0,2*pi,41);
    patch(ax,x+6*cos(theta),y+6*sin(theta),col,'EdgeColor','none');
end
end

function fn=pick_font(zh)
if zh
    faces=["Microsoft YaHei UI","Noto Sans CJK SC","Noto Sans SC","PingFang SC","Microsoft YaHei"];
else
    faces=["Arial","Liberation Sans","DejaVu Sans"];
end
candidates=faces(ismember(faces,string(listfonts)));
assert(~isempty(candidates),'Install a matching font or update pick_font.');
fn=char(candidates(1));
end

function value=choose(useSecond,a,b)
if useSecond, value=b; else, value=a; end
end

function valid_counts(v,n)
assert(all(n>0 & n==fix(n) & v>=0 & v<=n & v==fix(v)), ...
    'Counts must be integers with positive denominators.');
end

function export_plot(fig,dest)
drawnow;
print(fig,[dest '.png'],'-dpng','-r240');
print(fig,[dest '.svg'],'-dsvg','-vector');
print(fig,[dest '.pdf'],'-dpdf','-vector');
end
