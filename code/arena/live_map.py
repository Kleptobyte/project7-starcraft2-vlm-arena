"""Build an in-memory Flat64 fixture from a locally installed copy; no asset is distributed."""
from io import BytesIO
import random
import struct

import mpyq


def fixture_script(seed, gap, swap, layout):
    if gap not in (6,7,8) or layout not in ('line','stagger'): raise ValueError('Unknown fixture geometry')
    lines=['trigger arenaTimer;', 'trigger arenaRelease;', 'unit[6] arenaRoster;', 'bool ArenaSpawn(bool conditions, bool actions) {',
           '    if (!actions) { return true; }']
    for i in (0,1):
        life=[45,30,15]; random.Random(seed+i).shuffle(life)
        dx=(1 if i else -1)*(-1 if swap else 1)*gap/2
        for n, hp in enumerate(life):
            x=44+dx+((n-1)*(1 if dx<0 else -1) if layout=='stagger' else 0)
            y=42+(n-1)*1.5
            lines.extend([f'    UnitCreate(1, "Marine", 0, {i+1}, Point({x:.2f}, {y:.2f}), 270.0);',
                          f'    UnitSetPropertyFixed(UnitLastCreated(), c_unitPropLife, {hp}.0);',
                          f'    arenaRoster[{i*3+n}] = UnitLastCreated();',
                          f'    libNtve_gf_PauseUnit(arenaRoster[{i*3+n}], true);'])
    lines.extend(['    return true;', '}', 'bool ArenaRelease(bool conditions, bool actions) {',
                  '    if (!actions) { return true; }',
                  *[f'    libNtve_gf_PauseUnit(arenaRoster[{n}], false);' for n in range(6)],
                  '    PlayerModifyPropertyInt(1, c_playerPropVespene, c_playerPropOperSetTo, 7);',
                  '    return true;', '}', 'void ArenaInit() {', '    arenaTimer = TriggerCreate("ArenaSpawn");',
                  '    TriggerAddEventTimeElapsed(arenaTimer, 3.0, c_timeGame);',
                  '    arenaRelease = TriggerCreate("ArenaRelease");',
                  '    TriggerAddEventTimeElapsed(arenaRelease, 4.0, c_timeGame);', '}'])
    return '\n'.join(lines)+'\n'


def build_map(original, addition):
    """Write a standard uncompressed MPQ, using mpyq's hash implementation. Verify the round trip."""
    a=mpyq.MPQArchive(BytesIO(original)); fs={name:a.read_file(name) for name in a.files}
    target=b'MapScript.galaxy'; marker=b'void InitTriggers () {'
    if fs[target].count(marker)!=1: raise ValueError('Unrecognized Flat64 initialization')
    fs[target]=fs[target].replace(marker,addition.encode()+b'\n'+marker+b'\n    ArenaInit();')
    fs[b'(listfile)']=b'\r\n'.join(a.files)+b'\r\n'
    n=1
    while n<2*len(fs): n*=2
    ht=[b'\xff'*16]*n; bt=[]; data=bytearray(); mask=(1<<32)-1
    for i,(name,v) in enumerate(fs.items()):
        bucket=a._hash(name,'TABLE_OFFSET') % n
        while ht[bucket]!=b'\xff'*16: bucket=(bucket+1)%n
        ht[bucket]=struct.pack('<IIHHI',a._hash(name,'HASH_A'),a._hash(name,'HASH_B'),0,0,i)
        bt.append(struct.pack('<IIII',32+len(data),len(v),len(v),0x81000000)); data.extend(v)
    def table(parts,keyname):
        key=a._hash(keyname,'TABLE'); s=0xeeeeeeee; result=bytearray()
        for (word,) in struct.iter_unpack('<I',b''.join(parts)):
            s=(s+a.encryption_table[0x400+(key&255)])&mask
            result.extend(struct.pack('<I',(word^(key+s))&mask))
            key=(((~key<<21)+0x11111111)|(key>>11))&mask; s=(word+s+(s<<5)+3)&mask
        return result
    ho=32+len(data); bo=ho+16*n; size=bo+len(bt)*16
    header=struct.pack('<4sIIHHIIII',b'MPQ\x1a',32,size,0,5,ho,bo,n,len(bt))
    blob=bytes(header+data+table(ht,'(hash table)')+table(bt,'(block table)'))
    check=mpyq.MPQArchive(BytesIO(blob))
    if check.files!=a.files or any(check.read_file(f)!=v for f,v in fs.items()):
        raise RuntimeError('Flat64 member verification failed')
    return blob
