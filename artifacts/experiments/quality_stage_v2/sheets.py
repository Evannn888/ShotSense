from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'data/user_photo_diagnostics/quality-stage-v2'
OLD=ROOT/'data/user_photo_diagnostics/practical-stage-v1/evaluation'
for group in ('people','indoor','backlight','night','sunset','landscape'):
    sheet=Image.new('RGB',(1200,5*270),'white');draw=ImageDraw.Draw(sheet)
    for row in range(5):
        name=f'{group}-{row+1}'
        for col,(label,path) in enumerate([('Source',OLD/name/'decoded.png'),('Current',OLD/name/'default.png'),('DeepWB',OUT/name/'deep.png'),('MixedWB',OUT/name/'mixed.png')]):
            if path.exists():
                im=ImageOps.contain(Image.open(path),(295,240));sheet.paste(im,(col*300,row*270+25))
            draw.text((col*300+3,row*270+5),name+' '+label,fill='black')
    sheet.save(OUT/(group+'.jpg'),quality=95)
