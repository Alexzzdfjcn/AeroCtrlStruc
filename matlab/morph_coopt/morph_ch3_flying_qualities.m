function [q,violation] = morph_ch3_flying_qualities(s,cfg)
%MORPH_CH3_FLYING_QUALITIES Shared pitch/roll hard constraints and ranking penalty.
q=struct('pitch_rise_time_90_s',s(1).rise_time_90_s,'pitch_overshoot_pct',s(1).overshoot_pct, ...
    'pitch_hold_end_deg',s(1).hold_end_deg, ...
    'pitch_hold_error_pct',abs(s(1).hold_end_deg-cfg.pitch_command_deg)/cfg.pitch_command_deg*100, ...
    'roll_hold_end_deg',s(2).hold_end_deg,'roll_hold_reach_pct',s(2).hold_end_deg/cfg.roll_command_deg*100);
values=[q.pitch_rise_time_90_s q.pitch_overshoot_pct q.pitch_hold_error_pct q.roll_hold_reach_pct];
q.fq_pass=all(isfinite(values)) && all(values(1:3)<=[3 15 5]) && values(4)>=85;
penalties=[(values(1)-3)/3 (values(2)-15)/15 (values(3)-5)/5 (85-values(4))/85];
penalties(~isfinite(values))=10; violation=sum(max(0,penalties));
end
