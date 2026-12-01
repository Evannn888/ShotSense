"""Find a native 512px crop with the most newly-zero channels for review.

The transform is pointwise; each tile is evaluated against the source-bound
full-image plan and its global near-monochrome profile. This does not open any
heldout source or alter the renderer.
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT))
from src.photo_input import decode_photo
from src.film_style import VERSION, analyze_style, _check_plan, _render
SOURCE=ROOT/'data/user_photo_diagnostics/handoff-sources/ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg'
OUT=ROOT/'artifacts/experiments/color_lighting_v4_fresh/film_style_v2/native'
TILE=512

def sha(data): return hashlib.sha256(data).hexdigest()

def main():
    before=sha(SOURCE.read_bytes())
    source,icc=decode_photo(SOURCE)
    plan=analyze_style(source,'teal_orange')
    x,y,profile=_check_plan(source,plan,None,None)
    h,w=source.shape[:2]
    counts=np.zeros((h//TILE,w//TILE),dtype=np.int64)
    started=time.perf_counter()
    for ty in range(h//TILE):
        for tx in range(w//TILE):
            y0,x0=ty*TILE,tx*TILE
            tile=source[y0:y0+TILE,x0:x0+TILE]
            styled,_=_render(tile,plan,x,y,profile)
            counts[ty,tx]=np.count_nonzero((styled==0)&(tile!=0))
    ty,tx=np.unravel_index(int(counts.argmax()),counts.shape)
    y0,x0=int(ty*TILE),int(tx*TILE)
    original=source[y0:y0+TILE,x0:x0+TILE]
    styled,_=_render(original,plan,x,y,profile)
    canvas=Image.new('RGB',(TILE*2,TILE+28),'white')
    canvas.paste(Image.fromarray(original),(0,28));canvas.paste(Image.fromarray(styled),(TILE,28))
    draw=ImageDraw.Draw(canvas);draw.text((8,7),'source',fill='black');draw.text((TILE+8,7),'teal_orange v2',fill='black')
    path=OUT/f'teal_orange--worst_zero_channel_tile_y{y0}_x{x0}.png';canvas.save(path,format='PNG')
    receipt={'film_style_version':VERSION,'source_path':str(SOURCE.relative_to(ROOT)),'source_file_sha256_before':before,
       'source_file_sha256_after':sha(SOURCE.read_bytes()),'source_pixels_sha256':sha(memoryview(np.ascontiguousarray(source)).cast('B')),
       'decoded_size':[w,h],'decoded_icc_converted_to_srgb':bool(icc),'tile_size':[TILE,TILE],
       'tile_grid':[int(h//TILE),int(w//TILE)],'worst_tile_top_left_yx':[y0,x0],
       'new_zero_channel_count_in_tile':int(counts[ty,tx]),'tile_new_zero_channel_counts_sha256':sha(counts.tobytes()),
       'crop_path':str(path.relative_to(ROOT)),'crop_png_sha256':sha(path.read_bytes()),
       'elapsed_seconds':time.perf_counter()-started,
       'method':'Same source-bound full-image plan and image-global near-monochrome profile; call the candidate pointwise renderer on every native source tile. No heldout access.'}
    (OUT/'teal_orange_zero_channel_hotspot.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,indent=2,sort_keys=True))
if __name__=='__main__': main()
