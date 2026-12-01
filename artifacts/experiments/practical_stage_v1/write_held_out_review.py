import json
from pathlib import Path
rows=[
 ('people-4','tie','tie','Well-lit studio portrait; all changes are modest and no additional correction is clearly needed.'),
 ('people-5','tie','tie','Wall and clothing are readable already; slight floor/skin warmth changes do not establish an improvement.'),
 ('indoor-4','worse','tie','The bright restaurant becomes slightly yellower/warmer, especially white surfaces, with little visibility benefit.'),
 ('indoor-5','tie','tie','More interior visibility comes with flatter dark atmosphere and retained warm haze; spatial is almost indistinguishable from scene.'),
 ('backlight-4','tie','tie','The mushroom silhouette and luminous sky remain readable; modest warmth/lift gives no clear local benefit.'),
 ('backlight-5','tie','tie','Default reveals more ground but flattens it; scene/spatial preserve stronger sunlit separation. Preference is ambiguous.'),
 ('night-4','worse','tie','Already bright neon street has unnecessary warmth and stronger color; spatial is pixel-identical to scene.'),
 ('night-5','tie','tie','The snowy street keeps detail; a small warmth change is not clearly beneficial, and local shadow differences are subtle.'),
 ('sunset-4','tie','tie','Both source and warmer default preserve the sea/sky sunset; there is no decisive improvement.'),
 ('sunset-5','worse','tie','Default shifts the vivid orange sky toward yellow and diminishes the original color mood; silhouettes remain dark.'),
 ('landscape-4','tie','tie','Small foreground lift cannot recover the source motion blur; the color/luminance shift is an ambiguous tradeoff.'),
 ('landscape-5','worse','tie','The already saturated blue sky shifts brighter/cyan with little shadow need; spatial versus scene remains small.'),
]
out={'reviewer':'Codex visual inspection, not a human preference study',
 'scope':'All 12 held-out contact-sheet outputs after a single frozen inference pass. No human or expert target; already edited sources are possible.',
 'frozen_candidate_unchanged':True,
 'rows':[{'id':i,'default_vs_decoded':d,'spatial_vs_scene':s,'reason':r} for i,d,s,r in rows],
 'decision':'No local-tone promotion or optional UI integration: 12/12 held-out cases have no clear visual advantage over scene-only. Retain offline reproducible pilot. Current global LUT warmth and silhouette/indoor intent remain unresolved.'}
path=Path(__file__).with_name('held_out_visual_review.json');assert not path.exists()
path.write_text(json.dumps(out,indent=2)+'\n')
