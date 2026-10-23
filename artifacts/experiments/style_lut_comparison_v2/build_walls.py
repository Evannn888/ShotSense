"""Create consistent multi-source contact walls; only reads saved previews."""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont, ImageCms

HERE = Path(__file__).resolve().parent
ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def wall(photos, routes, target, title):
    cellw, cellh = 540, 370
    canvas = Image.new('RGB',(len(routes)*cellw,len(photos)*cellh+70),(245,245,243))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT,16); large = ImageFont.truetype(FONT,22)
    draw.text((12,10),title,font=large,fill=(20,20,20))
    for j,route in enumerate(routes):
        draw.text((j*cellw+12,44),route,font=font,fill=(50,50,50))
    for i,photo in enumerate(photos):
        output = {o['route']:o for o in photo['outputs']}
        for j,route in enumerate(routes):
            x,y = j*cellw,i*cellh+70
            with Image.open(HERE/output[route]['preview_path']) as im:
                image=im.convert('RGB');image.thumbnail((520,328),Image.Resampling.LANCZOS)
                canvas.paste(image,(x+(cellw-image.width)//2,y+30+(328-image.height)//2))
            draw.text((x+10,y+5),photo['id'],font=font,fill=(40,40,40))
    target.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(target,quality=95,subsampling=0,icc_profile=ICC)


def build():
    receipt = json.loads((HERE/'run_receipt.json').read_text())
    photos = receipt['photos']
    for start in range(0,len(photos),6):
        rows = photos[start:start+6]
        for name,routes in {
            'warm':['original','old_warm_film_70','kodak_portra_160_70'],
            'clean':['original','old_clean_film_70','fuji_400h_70'],
            'cinema':['original','old_teal_orange_70','fuji_provia_100f_100'],
        }.items():
            wall(rows,routes,HERE/'walls'/f'{name}-{start//6+1:02d}.jpg',
                 f'{len(photos)} real photos | page {start//6+1} | {name}')
    examples = ['history-scene-day_portrait','history-quality-second-backlight-1',
                'history-quality-fresh-indoor-2','landscape_flatlight-28787309']
    byid = {p['id']:p for p in photos}
    wall([byid[p] for p in examples],['original','old_warm_film_70','kodak_portra_160_70'],
         HERE/'comparison_wall.jpg','Expanded comparison | Original / Current Warm 70 / Portra 160 70')


if __name__ == '__main__':
    build()
