function rtm_json(file,value)
%RTM_JSON Human-readable result metadata.
rtm_text(file,string(jsonencode(value,PrettyPrint=true)));
end
