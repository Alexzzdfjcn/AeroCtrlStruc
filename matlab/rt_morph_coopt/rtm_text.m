function rtm_text(file,value)
%RTM_TEXT UTF-8 output without a byte order mark.
fid=fopen(file,'w','n','UTF-8'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',value);
end
