"""Make a side-by-side clip from recorded native observations; no game or model access."""
import argparse
import hashlib
import json
import math
from bisect import bisect_right
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

FPS=8
METHODS={'dense':'Frequent requests','event':'Requests after game changes'}


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def font(size):
    for name in ('Arial.ttf','/System/Library/Fonts/Supplemental/Arial.ttf','DejaVuSans.ttf'):
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default()


def read_game(path, with_positions=False):
    states=[s for s in (json.loads(line) for line in (path/'environment.jsonl').read_text().splitlines()) if s['type']=='state']
    start=states[0]['wall_since_setup'];frames=[]
    for state in states:
        first=state['players'][0];fn=first['frame']
        if digest(path/fn)!=first['frame_sha256']: raise ValueError(f'Changed source frame: {fn}')
        count=sum(u['side']=='friendly' and u['health']>0 for p in state['players'] for u in p['units'])
        frames.append(dict(frame=fn,sha256=first['frame_sha256'],loop=first['game_loop'],seconds=state['wall_since_setup']-start,alive=count))
        if with_positions:
            visible = {u['tag']: u for p in state['players'] for u in p['units'] if u['health'] > 0}
            frames[-1]['visible'] = [{k: u[k] for k in ('tag', 'side', 'x', 'y')} for u in visible.values()]
    if [f['seconds'] for f in frames]!=sorted(f['seconds'] for f in frames):raise ValueError('Reversed observation clock')
    end=states[-1]['terminal']
    if end is None:raise ValueError('No end condition')
    label='Time limit' if end['truncation'] else 'Win' if end['winner']=='agents' else 'Defeat' if end['winner']=='bot' else 'Draw'
    return frames,label


def position_plot(draw, origin, units, bounds):
    left, top = origin
    xmin, xmax, ymin, ymax = bounds
    scale = min(202 / max(1, xmax - xmin), 130 / max(1, ymax - ymin))
    draw.rectangle((left, top, left + 226, top + 150), fill='#f1f5f7')
    for unit in units:
        x = left + 113 + (unit['x'] - (xmin + xmax) / 2) * scale
        y = top + 75 - (unit['y'] - (ymin + ymax) / 2) * scale
        if unit['side'] == 'friendly':
            draw.ellipse((x-4, y-4, x+4, y+4), fill='#23628a')
        else:
            draw.polygon([(x,y-5), (x-5,y+4), (x+5,y+4)], fill='#ae5829')


def render(campaign, output, setup=None, input_time=None):
    cfg = json.loads((campaign / 'plan.json').read_text())
    scenarios = {row['context_id']: row for row in cfg['evaluation']}
    ctx = setup or cfg['evaluation'][0]['context_id']
    scenario = scenarios[ctx]
    arms = {m: (f'{m}_{input_time}' if input_time else m) for m in METHODS}
    data={}; paths={}; end={}; times={}
    calls = {}
    for m in METHODS:
        paths[m]=campaign/'evaluation'/ctx/arms[m]
        data[m],end[m]=read_game(paths[m], with_positions=bool(input_time));times[m]=[f['seconds'] for f in data[m]]
        if input_time:
            calls[m] = [json.loads(line)['service']['loop'] for line in (paths[m]/'issued.jsonl').read_text().splitlines()]
            if calls[m] != sorted(calls[m]):
                raise ValueError('Model calls out of game-clock order')
    if input_time:
        units = [u for frames in data.values() for frame in frames for u in frame['visible']]
        bounds = (min(u['x'] for u in units), max(u['x'] for u in units),
                  min(u['y'] for u in units), max(u['y'] for u in units))
    duration=max(t[-1] for t in times.values());title=font(21);sub=font(17)
    video=output/'example.mp4';w,h=1280,684 if input_time else 554
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(FPS),
         '-i','pipe:0','-an','-vcodec','libx264','-threads','2','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(video)]
    previous={}; native={}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        try:
            for number in range(math.ceil((duration+1)*FPS)+1):
                t=number/FPS;canvas=Image.new('RGB',(w,h),'white');draw=ImageDraw.Draw(canvas)
                for j,(m,name) in enumerate(METHODS.items()):
                    idx=max(0,bisect_right(times[m],t)-1);frame=data[m][idx];x=j*640
                    if previous.get(m)!=idx:
                        with Image.open(paths[m]/frame['frame']) as img:
                            if img.size!=(640,480):raise ValueError('Unexpected native frame dimensions')
                            native[m]=img.convert('RGB')
                        previous[m]=idx
                    heading = name
                    if input_time:
                        capture = 'fresh view' if input_time == 'service' else 'queued view'
                        heading = ('Frequent requests' if m == 'dense' else 'Event rule') + '  |  ' + capture
                    canvas.paste(native[m],(x,36));draw.text((x+12,5),heading,font=title,fill='#142731')
                    status=end[m] if t>=times[m][-1] else 'Playing'
                    if input_time:
                        position_plot(draw, (x+10, 524), frame['visible'], bounds)
                        draw.text((x+252, 533), 'Positions from the game log', font=title, fill='#142731')
                        draw.ellipse((x+253, 574, x+261, 582), fill='#23628a')
                        draw.text((x+269, 565), 'Friendly', font=sub, fill='#243a43')
                        draw.polygon([(x+360,573), (x+355,582), (x+365,582)], fill='#ae5829')
                        draw.text((x+374, 565), 'Visible enemy', font=sub, fill='#243a43')
                        draw.text((x+252,603), f"Friendly Marines: {frame['alive']}/3      Model calls: {bisect_right(calls[m], frame['loop'])}", font=sub, fill='#243a43')
                        draw.text((x+252,637), f"{min(t,times[m][-1]):.1f} s     {status}", font=title, fill='#142731')
                    else:
                        draw.text((x+12,524),f"{min(t,times[m][-1]):.1f} s     Friendly Marines: {frame['alive']}/3     {status}",font=sub,fill='#243A43')
                enc.stdin.write(canvas.tobytes())
        finally: enc.stdin.close()
        if enc.wait()!=0: raise RuntimeError('Video encoding failed')
    receipt={'context':ctx,'seed':scenario['seed'],'selection':('Named setup from the saved games.' if setup else 'First setup in the locked execution order.'),
             'timing':'Seconds since the first recorded observation in each game. Native RGB frames are held between observations and after game end; this is observation playback.',
             'fps':FPS,'source_root':'evaluation/'+ctx,'final_status':end,'video_sha256':digest(video),'frames':data}
    if input_time:
        receipt['source_arms'] = arms
        receipt['call_start_loops'] = calls
        receipt['source_sha256'] = {m: {name: digest(paths[m]/name) for name in ('environment.jsonl','issued.jsonl')} for m in arms}
    (output/'example.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('frames','timing')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('campaign',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--setup', help='Recorded setup ID (default: first setup in the plan)')
    parser.add_argument('--input-time', choices=['admission', 'service'], help='Select a pair from the four-condition study')
    args=parser.parse_args();render(args.campaign,args.output,args.setup,args.input_time)
