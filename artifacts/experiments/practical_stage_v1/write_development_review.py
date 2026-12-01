import json
from pathlib import Path

rows = [
 ('people-1','worse','tie','Default makes an already green/warm portrait yellower; scene and spatial retain a darker hood and less yellow face.'),
 ('people-2','tie','tie','Default improves face visibility but warms hair and flattens the dark background; scene/spatial are more restrained.'),
 ('people-3','tie','tie','Brighter skin is plausible, but warmer skin and brighter yellow-green foliage are a tradeoff; no clear spatial advantage.'),
 ('indoor-1','tie','tie','Useful shadow visibility, with visible source grain and a modest color shift; spatial versus scene is too small to prefer.'),
 ('indoor-2','worse','tie','Already bright white booth surfaces acquire a cream/yellow cast; more lift is unnecessary.'),
 ('indoor-3','worse','tie','Existing mixed warm/green illumination remains and warm wall/table tones become stronger; tone weighting cannot repair this cast.'),
 ('backlight-1','tie','tie','Slightly brighter flower with retained sky; orange saturation is already strong and the local change is subtle.'),
 ('backlight-2','worse','tie','The translucent green leaf becomes yellower; spatial is nearly the same as scene at this viewing size.'),
 ('backlight-3','tie','tie','Small warm/luminance change to an already translucent leaf; no convincing visibility benefit.'),
 ('night-1','tie','tie','A little additional building visibility, but an already processed HDR-like source risks flatter blacks; no clear local advantage.'),
 ('night-2','worse','tie','Concrete and sky shift slightly warmer without a clear need for lift.'),
 ('night-3','tie','tie','Street details become visible but orange lighting also strengthens; preserving darkness is a reasonable alternative.'),
 ('sunset-1','worse','tie','Default makes dark mountain silhouettes redder and hazier; scene/spatial better preserve the original mood.'),
 ('sunset-2','worse','tie','Warm lift/color shift adds little to an intentional hand silhouette; scene/spatial stay closer to the source.'),
 ('sunset-3','worse','tie','Default lightens the black dune and reduces silhouette separation; scene/spatial retain the intent better.'),
 ('landscape-1','worse','tie','Foreground visibility improves but foliage becomes more yellow and the hazy warm sky is not corrected.'),
 ('landscape-2','better','tie','Rock and vegetation shadows become more readable while the bright mountain/sky structure remains visible.'),
 ('landscape-3','better','better','Default reveals useful road/vegetation detail; spatial slightly restrains broad shadow flattening versus scene, with a very small margin.'),
]
out={'reviewer':'Codex visual inspection, not a human preference study',
     'scope':'All 18 development overview contact-sheet outputs; native crops assessed separately. Labels are subjective and conservative.',
     'frozen_candidate_unchanged':True,
     'rows':[{'id':i,'default_vs_decoded':d,'spatial_vs_scene':s,'reason':r} for i,d,s,r in rows],
     'decision_before_held_out':'Do not promote spatial candidate or scene policy. Inspect held-out once without retuning. Prioritize cast/mood failures over tiny local-tone changes.'}
path=Path(__file__).with_name('development_visual_review.json')
assert not path.exists()
path.write_text(json.dumps(out,indent=2)+'\n')
