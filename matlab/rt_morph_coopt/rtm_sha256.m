function hex = rtm_sha256(bytes)
%RTM_SHA256 Lowercase SHA-256 hex digest with non-JVM fallback on Linux.
if ~isa(bytes,'uint8'), bytes=uint8(bytes); end
if usejava('jvm')
    digest=java.security.MessageDigest.getInstance('SHA-256').digest(bytes);
    hex=lower(reshape(dec2hex(typecast(digest,'uint8'),2)',1,[]));
    return;
end
tmp=tempname;
cleanup=onCleanup(@()deleteIfExists(tmp));
fid=fopen(tmp,'wb'); assert(fid>=0,'RTM:HashIO','Cannot create temporary file for SHA-256.');
fwrite(fid,bytes,'uint8'); fclose(fid);
[status,out]=system(sprintf('sha256sum "%s"',tmp));
clear cleanup
assert(status==0,'RTM:HashTool','sha256sum failed without JVM.');
tokens=strsplit(strtrim(out));
hex=lower(tokens{1});
assert(numel(hex)==64,'RTM:HashParse','Invalid SHA-256 digest length.');
end

function deleteIfExists(path)
if isfile(path), delete(path); end
end
