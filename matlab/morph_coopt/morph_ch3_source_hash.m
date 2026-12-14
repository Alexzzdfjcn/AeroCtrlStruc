function key = morph_ch3_source_hash(text)
%MORPH_CH3_SOURCE_HASH SHA-256 over UTF-8, using only base MATLAB (no JVM).
bytes=unicode2native(char(text),'UTF-8'); bitLength=8*numel(bytes);
lengthBytes=zeros(1,8,'uint8');
for j=1:8, lengthBytes(j)=uint8(mod(floor(bitLength/256^(8-j)),256)); end
padding=mod(56-mod(numel(bytes)+1,64),64);
bytes=[bytes uint8(128) zeros(1,padding,'uint8') lengthBytes];
h=uint32(hex2dec(split("6a09e667 bb67ae85 3c6ef372 a54ff53a 510e527f 9b05688c 1f83d9ab 5be0cd19")))';
k=uint32(hex2dec(split("428a2f98 71374491 b5c0fbcf e9b5dba5 3956c25b 59f111f1 923f82a4 ab1c5ed5 "+ ...
    "d807aa98 12835b01 243185be 550c7dc3 72be5d74 80deb1fe 9bdc06a7 c19bf174 "+ ...
    "e49b69c1 efbe4786 0fc19dc6 240ca1cc 2de92c6f 4a7484aa 5cb0a9dc 76f988da "+ ...
    "983e5152 a831c66d b00327c8 bf597fc7 c6e00bf3 d5a79147 06ca6351 14292967 "+ ...
    "27b70a85 2e1b2138 4d2c6dfc 53380d13 650a7354 766a0abb 81c2c92e 92722c85 "+ ...
    "a2bfe8a1 a81a664b c24b8b70 c76c51a3 d192e819 d6990624 f40e3585 106aa070 "+ ...
    "19a4c116 1e376c08 2748774c 34b0bcb5 391c0cb3 4ed8aa4a 5b9cca4f 682e6ff3 "+ ...
    "748f82ee 78a5636f 84c87814 8cc70208 90befffa a4506ceb bef9a3f7 c67178f2")));
for block=1:64:numel(bytes)
    words=zeros(1,64,'uint32');
    for j=1:16
        b=double(bytes(block+4*(j-1)+(0:3)));
        words(j)=uint32(b*[16777216;65536;256;1]);
    end
    for j=17:64
        s0=bitxor(bitxor(rotate(words(j-15),7),rotate(words(j-15),18)),bitshift(words(j-15),-3));
        s1=bitxor(bitxor(rotate(words(j-2),17),rotate(words(j-2),19)),bitshift(words(j-2),-10));
        words(j)=add32([words(j-16) s0 words(j-7) s1]);
    end
    a=h(1); b=h(2); c=h(3); d=h(4); e=h(5); f=h(6); g=h(7); z=h(8);
    for j=1:64
        s1=bitxor(bitxor(rotate(e,6),rotate(e,11)),rotate(e,25));
        choose=bitxor(bitand(e,f),bitand(bitcmp(e),g));
        first=add32([z s1 choose k(j) words(j)]);
        s0=bitxor(bitxor(rotate(a,2),rotate(a,13)),rotate(a,22));
        majority=bitxor(bitxor(bitand(a,b),bitand(a,c)),bitand(b,c));
        second=add32([s0 majority]);
        z=g; g=f; f=e; e=add32([d first]); d=c; c=b; b=a; a=add32([first second]);
    end
    h=uint32(mod(double(h)+double([a b c d e f g z]),4294967296));
end
key=lower(reshape(dec2hex(h,8)',1,[]));
end

function result=rotate(value,n)
result=bitor(bitshift(value,-n),bitshift(value,32-n));
end

function result=add32(values)
result=uint32(mod(sum(double(values)),4294967296));
end
