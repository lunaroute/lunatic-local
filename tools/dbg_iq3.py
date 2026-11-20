import struct, re
src = open('crates/quant/src/ggml_tables.rs').read()
def get(name):
    m = re.search(r'pub const '+name+r': \[(u8|u32|u64); (\d+)\] = \[(.*?)\];', src, re.S)
    return [int(v.strip(),0) for v in m.group(3).replace('\n',' ').split(',') if v.strip()]
G3 = get('IQ3XXS_GRID'); KS = get('KSIGNS_IQ2XS'); KM = get('KMASK_IQ2XS')
fx = open('crates/quant/tests/fixtures/iq3_xxs.bin','rb').read()
raw = fx[10:10+4*98]
exp = list(struct.unpack('<%df' % (4*256), fx[10+4*98:]))
def fp16(bits): return struct.unpack('<e',struct.pack('<H',bits))[0]
block = raw[:98]
d = fp16(block[0]|(block[1]<<8))
qs = block[2:98]; ss = qs[64:96]
sim = []
for ib32 in range(8):
    aux = int.from_bytes(ss[4*ib32:4*ib32+4],'little')
    db = d*(0.5+(aux>>28))*0.5
    for l in range(4):
        signs = KS[(aux>>(7*l))&127]
        i1 = qs[8*ib32+2*l]; i2 = qs[8*ib32+2*l+1]
        g1 = int(G3[i1]).to_bytes(4,'little'); g2 = int(G3[i2]).to_bytes(4,'little')
        if ib32 == 0 and l == 0:
            print(f"d={d} aux={aux:#010x} db={db} signs={signs} i1={i1} i2={i2}")
            print(f"  g1={list(g1)} g2={list(g2)} km={KM}")
        for j in range(4):
            sim.append(db*g1[j]*(1 if not signs&KM[j] else -1))
            sim.append(db*g2[j]*(1 if not signs&KM[j+4] else -1))
print("sim[0:8] =", [round(v,4) for v in sim[:8]])
print("fx [0:8] =", [round(v,4) for v in exp[:8]])
