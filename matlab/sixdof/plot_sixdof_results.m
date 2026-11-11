function plot_sixdof_results(analysis,cases)
%PLOT_SIXDOF_RESULTS Replot saved histories without integrating the model.
labels={"无操纵滑翔","升降舵双脉冲"}; colors=lines(2);
specs={{'mach','alpha_deg','beta_deg','altitude_m'}, ...
    {'roll_deg','pitch_deg','yaw_deg','q_deg_s'}, ...
    {'elevator_deg','left_tip_dz_m','right_tip_dz_m','tail_dz_m'}};
files={'flight_response.png','attitude_response.png','elastic_response.png'};
axisLabels={{'马赫数','攻角 (deg)','侧滑角 (deg)','高度变化 (m)'}, ...
    {'滚转角 (deg)','俯仰角 (deg)','偏航角 (deg)','俯仰角速度 (deg/s)'}, ...
    {'升降舵角 (deg)','左翼尖弹性增量 Z (m)','右翼尖弹性增量 Z (m)','尾端弹性增量 Z (m)'}};
for p=1:3
    fig=figure('Visible','off','Color','w','Position',[100,100,1100,720]); tiledlayout(2,2);
    for j=1:4
        nexttile; hold on
        for k=1:2
            values=cases(k).flight.(specs{p}{j});
            if p==1 && j==4, values=values-values(1); end
            plot(cases(k).time,values,'Color',colors(k,:),'LineWidth',1.2);
        end
        xlabel('时间 (s)'); ylabel(axisLabels{p}{j}); grid on
        ax=gca; ax.FontName='Microsoft YaHei';
        if j==1, legend(labels,'Location','best'); end
    end
    sgtitle('初始 Ma4 / 15 km，无推力','FontName','Microsoft YaHei');
    exportgraphics(fig,fullfile(analysis,files{p}),'Resolution',160); close(fig)
end
end
