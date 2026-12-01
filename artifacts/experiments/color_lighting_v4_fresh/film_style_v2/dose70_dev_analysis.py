"""Create development-only 70% look-dose outputs from frozen style100 renders.

This deliberately does not call the full renderer for the development photos.
The existing candidate renders are quantized uint8 style=1 endpoints, and
compose() forms partial style by exactly source + alpha*(styled-source),
round-half-up, clip, uint8. Small array checks assert this equivalence.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from src.photo_input import decode_photo
from src.photo_engine import encode_png
from src.film_style import PRESETS, VERSION, analyze_style, compose
BASE=ROOT/'artifacts/experiments/color_lighting_v4_fresh/film_style_v2'
ENG=BASE/'engineering'
OUT=BASE/'dose70_dev'
IDS=['portrait_skin-07','landscape_flatlight-28787309','night_dimintent-11866546']

def arrsha(a): return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()
def filesha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def blend(src, styled, alpha):
    return np.floor(src.astype(np.float32)+alpha*(styled.astype(np.float32)-src.astype(np.float32))+.5).clip(0,255).astype(np.uint8)
def zero_summary(src, out):
    src_zero=(src==0).sum(axis=(0,1),dtype=np.int64)
    new_zero=((out==0)&(src!=0)).sum(axis=(0,1),dtype=np.int64)
    nonzero=src.size//3-src_zero
    return {'source_zero_channels_by_rgb':src_zero.astype(int).tolist(),
            'new_zero_channels_by_rgb':new_zero.astype(int).tolist(),
            'new_zero_channels_total':int(new_zero.sum()),
            'new_zero_pct_of_nonzero_source_channels_by_rgb':[round(100*int(n)/max(1,int(d)),6) for n,d in zip(new_zero,nonzero)],
            'new_allblack_positions':int((np.all(out==0,axis=-1)&~np.all(src==0,axis=-1)).sum()),
            'new_255_channels':int(((out==255)&(src!=255)).sum())}
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # Exact equivalence check on small image arrays, before deriving cached full-resolution renders.
    small=np.tile(np.array([[[33,84,145],[82,151,101],[188,127,92],[232,230,220]]],dtype=np.uint8),(23,19,1))
    dose_checks={}
    for preset in PRESETS:
        plan=analyze_style(small,preset)
        _,full=compose(small,plan,style_strength=1)
        _,partial=compose(small,plan,style_strength=.7)
        expected=blend(small,full,.7)
        assert np.array_equal(partial,expected),f'compose .7 mismatch for {preset}'
        dose_checks[preset]={'compose_style_0_7_equals_round_half_up_source_plus_0_7_delta':True,
                             'full_sha256':arrsha(full),'style_0_7_sha256':arrsha(partial)}

    records=[]
    overview_rows=[]
    for image_id in IDS:
        rec=json.loads((ENG/f'{image_id}.json').read_text())
        assert rec['split']=='development',image_id
        source_path=ROOT/rec['source_path']
        source,icc=decode_photo(source_path)
        assert arrsha(source)==rec['source_rgb_sha256'],f'source mismatch {image_id}'
        row=[('source',source)]
        for preset in PRESETS:
            png_path=ENG/image_id/f'{preset}.png'
            with Image.open(png_path) as image:
                image.load()
                assert image.mode=='RGB' and image.size==(source.shape[1],source.shape[0])
                styled=np.asarray(image).copy()
            block=rec['style_candidate'][preset]
            assert arrsha(styled)==block['output_rgb_sha256'],f'cached full render mismatch {image_id} {preset}'
            partial=blend(source,styled,.7)
            partial_path=OUT/f'{image_id}--{preset}--style070.png'
            payload=encode_png(partial)
            partial_path.write_bytes(payload)
            with Image.open(partial_path) as image:
                image.load(); decoded=np.asarray(image)
                assert image.mode=='RGB' and image.size==(source.shape[1],source.shape[0])
                assert np.array_equal(decoded,partial)
                has_srgb='srgb' in image.info or 'icc_profile' in image.info
            row.append((preset,partial))
            if preset=='teal_orange': row.append(('teal_orange style100',styled))
            records.append({'id':image_id,'split':'development','category':rec['category'],'source_path':rec['source_path'],
                'source_file_sha256':rec['source_file_sha256'],'source_rgb_sha256':arrsha(source),
                'preset':preset,'source_and_cached_style100_blended':True,'style_strength':.7,'technical_strength':0.0,
                'cached_style100_png_sha256':filesha(png_path),'cached_style100_rgb_sha256':arrsha(styled),
                'style070_png_path':str(partial_path.relative_to(ROOT)),'style070_png_sha256':filesha(partial_path),
                'style070_rgb_sha256':arrsha(partial),'style070_srgb_metadata':bool(has_srgb),
                'style100_zero_summary':zero_summary(source,styled),'style070_zero_summary':zero_summary(source,partial)})
        overview_rows.append(row)
        del source

    # Add the 50.33 MP warm-reviewed hotspot as a 3-panel dose comparison.
    source_path=ROOT/'data/user_photo_diagnostics/handoff-sources/ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg'
    source,icc=decode_photo(source_path)
    crop_receipt=json.loads((BASE/'native/teal_orange_zero_channel_hotspot.json').read_text())
    y0,x0=crop_receipt['worst_tile_top_left_yx']; tile_h,tile_w=crop_receipt['tile_size']
    left_right=Image.open(ROOT/crop_receipt['crop_path']).convert('RGB')
    src_crop=source[y0:y0+tile_h,x0:x0+tile_w].copy()
    cached_source_crop=np.asarray(left_right.crop((0,28,tile_w,28+tile_h))).copy()
    cached_full100=np.asarray(left_right.crop((tile_w,28,tile_w*2,28+tile_h))).copy()
    assert np.array_equal(src_crop,cached_source_crop),'saved hotspot source does not match decoded source'
    style070_crop=blend(src_crop,cached_full100,.7)
    panel=Image.new('RGB',(tile_w*3,tile_h+28),'white');draw=ImageDraw.Draw(panel)
    for i,(label,pixels) in enumerate((('source',src_crop),('teal_orange style070',style070_crop),('teal_orange style100 cached',cached_full100))):
        draw.text((i*tile_w+8,7),label,fill='black');panel.paste(Image.fromarray(pixels),(i*tile_w,28))
    tile_path=OUT/f'teal_orange--native50mp-hotspot--source-style070-style100.png';panel.save(tile_path)
    native_crop={'source_path':str(source_path.relative_to(ROOT)),'source_file_sha256':filesha(source_path),
      'source_rgb_sha256':arrsha(source),'decoded_size':[source.shape[1],source.shape[0]],
      'source_icc_converted_to_srgb':bool(icc),'top_left_yx':[y0,x0],'size':[tile_w,tile_h],
      'style100_cache_source':'native/teal_orange--worst_zero_channel_tile_y5632_x1536.png; right panel extracted exactly',
      'style070_blend_semantics':'floor(source + 0.7*(cached_style100_uint8-source) + 0.5), clipped to [0,255], uint8',
      'style100_zero_summary':zero_summary(src_crop,cached_full100),'style070_zero_summary':zero_summary(src_crop,style070_crop),
      'three_panel_png_path':str(tile_path.relative_to(ROOT)),'three_panel_png_sha256':filesha(tile_path)}
    # Save one contact sheet for review, sized consistently while keeping native style070 PNGs above.
    max_w=520; gap=12; header=24; row_h=max(max(int(p.shape[0]*max_w/p.shape[1]) for _,p in r) for r in overview_rows)
    canvas=Image.new('RGB',(max_w*5+gap*6,(row_h+header)*len(overview_rows)+gap*(len(overview_rows)+1)),'#f2f2f2')
    draw=ImageDraw.Draw(canvas)
    for ri,row in enumerate(overview_rows):
        y=gap+ri*(row_h+header+gap)
        for ci,(label,pixels) in enumerate(row):
            x=gap+ci*(max_w+gap)
            draw.text((x,y),label,fill='black')
            thumb=Image.fromarray(pixels)
            thumb.thumbnail((max_w,row_h),Image.Resampling.LANCZOS)
            canvas.paste(thumb,(x,y+header))
    contact=OUT/'style070_dev_overview.jpg';canvas.save(contact,quality=90)
    result={'schema_version':1,'version':VERSION,'scope':'Style-strength calibration on three existing development images plus one cached 50.33MP hotspot tile; no heldout reads; no full style renders rerun.',
      'exact_compose_semantics_check':dose_checks,'style070_dev_records':records,'native50mp_hotspot':native_crop,
      'overview_path':str(contact.relative_to(ROOT)),'overview_sha256':filesha(contact),
      'style070_output_paths':[r['style070_png_path'] for r in records]}
    (OUT/'dose70_validation.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
