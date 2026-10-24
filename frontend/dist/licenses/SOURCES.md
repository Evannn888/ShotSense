# Saved manual-study samples: sources and limitations

This local frontend displays previously saved previews and true512-pixel native crops. It does not infer a new result, edit uploads, or select an automatically preferred style. “Original” is the fixed camera-WB RAW basic development. Gentle/strong are explicit manual versions, and palette blends are fixed70%. Source labels, notes and camera information are display metadata only.

All12images are reused TRAIN development examples from MIT-Adobe FiveK. They are not new held-out photos or an independent human preference study. Read the unchanged [Adobe](LicenseAdobe.txt) and [Adobe+MIT](LicenseAdobeMIT.txt) research-license notices. The per-file choice between those two notices was not established locally; both are retained. Do not infer a commercial-use grant or verified photographer identity from DNG metadata.

The Portra400/Fuji400H Hald looks are credited to Pat David in the pinned Natron collection `af7b50d4caf6244fb6895a647f5b6a84efe7931a`, which declares CC BY-SA4.0. Film names are third-party approximations, not film-company certification or endorsement. The project Teal style is a separate current deterministic look.

- [Unchanged Natron attribution/license/trademark declaration](Natron-UPSTREAM-README.md)
- [Existing collection provenance](Natron-PROVENANCE.md)
- [Pinned asset manifest](Natron-asset-manifest.json)

Only previews/crops are copied here. Native PNGs remain in place and may be downloaded only through the separately checked local allowlist. No external image/script requests are required.

## Source-photo metadata

### raw-a0133 — 室内幼童

- DNG: `a0133-050724_185320__I2E5160.dng`
- Metadata credit: Individual source photographer not identified in local DNG header
- Camera: Canon EOS-1D Mark II
- Fixed native development: 3522×2348 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a0133-050724_185320__I2E5160.dng
- Development observation: 手动提亮让幼童的脸、眼睛和手臂更易看清；暖色配色是个人风格选择。 较强版本也会显露源中颗粒，整体室内暗调会变浅；不是细节恢复。

### raw-a0472 — 日光逆光儿童

- DNG: `a0472-MB_040506_010.dng`
- Metadata credit: Mark Beckelman
- Camera: Canon EOS DIGITAL REBEL
- Fixed native development: 3088×2055 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a0472-MB_040506_010.dng
- Development observation: 手动明暗可改善逆光脸部可读性，配色可再按喜好选择。 发丝和亮背景仍很强；更亮不代表高光恢复或局部补光。

### raw-a1603 — 车内弱光人物

- DNG: `a1603-MB_070908_037.dng`
- Metadata credit: Mark Beckelman
- Camera: Canon EOS 5D
- Fixed native development: 2920×4386 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a1603-MB_070908_037.dng
- Development observation: 较强手动版本使笑容和衣服更能辨认，人物仍明显暗于窗外。 实际原生裁切中粗颗粒和色噪明显；这不是干净的人像修复或降噪。

### raw-a3663 — 窗边室内人物

- DNG: `a3663-dvf_087.dng`
- Metadata credit: Individual source photographer not identified in local DNG header
- Camera: Leica Camera AG M8 Digital Camera
- Fixed native development: 3920×2638 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a3663-dvf_087.dng
- Development observation: 原片的人物已经可读，窗和墙本来就很亮。 较强版本会使画面和粉色肤色更浅，未必比原片或温和版更好。

### raw-a3746 — 烛光弱光人物

- DNG: `a3746-_I2E5991.dng`
- Metadata credit: Individual source photographer not identified in local DNG header
- Camera: Canon EOS-1D Mark II
- Fixed native development: 2348×3522 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a3746-_I2E5991.dng
- Development observation: 提亮会让烛光中的脸和肩部更易看见。 皮肤的橙色与颗粒更显，暗背景和烛光气氛变浅；应由用户主动选择。

### raw-a0072 — 有窗室内

- DNG: `a0072-IMG_5048.dng`
- Metadata credit: unknown
- Camera: Canon EOS DIGITAL REBEL XTi
- Fixed native development: 2602×3906 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a0072-IMG_5048.dng
- Development observation: 较强手动版本明显提高窗框、地板、地毯和家具的可读性。 源中颗粒仍在，明窗也仍很亮；未进行降噪或窗外高光重建。

### raw-a2009 — 暖灯酒店室内

- DNG: `a2009-jn_20080129_Las_Vegas_0123.dng`
- Metadata credit: Jason Nadler
- Camera: Canon EOS 30D
- Fixed native development: 2348×3522 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a2009-jn_20080129_Las_Vegas_0123.dng
- Development observation: 较强版本会使酒店室内更亮，但很强的暖黄光仍然存在。 现成配色和提亮没有解决中性色问题，不能把亮度改变当作白平衡已修好。

### raw-a1305 — 河流城市风景

- DNG: `a1305-NKIM_MG_6827.dng`
- Metadata credit: Nicole N. Kim
- Camera: Canon EOS 40D
- Fixed native development: 3908×2602 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a1305-NKIM_MG_6827.dng
- Development observation: 手动提亮可得到更明亮的旅行记录感。 较强版本会削弱云、天空和河水的浓淡层次，偏好取决于想保留的气氛。

### raw-a1788 — 玫瑰与绿叶

- DNG: `a1788-IMG_4387.dng`
- Metadata credit: Individual source photographer not identified in local DNG header
- Camera: Canon EOS DIGITAL REBEL XSi
- Fixed native development: 2856×4290 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a1788-IMG_4387.dng
- Development observation: 原片的玫瑰本来就鲜亮、可读。 较强版本使花瓣和背景更亮、更浅，不应默认认为更亮就是更好。

### raw-a1417 — 室内窗边逆光狗

- DNG: `a1417-IMG_0012.dng`
- Metadata credit: Individual source photographer not identified in local DNG header
- Camera: Canon EOS 40D
- Fixed native development: 2602×3908 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a1417-IMG_0012.dng
- Development observation: 较强版本可呈现更多窗边主体与家具轮廓。 夕阳眩光和暖雾感也更铺开，剪影层次会变浅；并非局部主体重照明。

### raw-a2754 — 宠物与室内光斑

- DNG: `a2754-_DSC7455.dng`
- Metadata credit: DAMIAN WAMPLER
- Camera: NIKON CORPORATION NIKON D700
- Fixed native development: 2844×4284 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a2754-_DSC7455.dng
- Development observation: 较强版本让狗背部和门边暗处稍易看见。 亮地板也更抢眼，狗脸仍很暗；整体提亮未解决局部阴影问题。

### raw-a4485 — 落日逆光骑车人

- DNG: `a4485-_DSC0026.dng`
- Metadata credit: Individual source photographer not identified in local DNG header
- Camera: NIKON CORPORATION NIKON D70s
- Fixed native development: 2014×3040 pixels; all variants retain this geometry.
- Source page: https://data.csail.mit.edu/graphics/fivek/
- Recorded source URL: https://data.csail.mit.edu/graphics/fivek/img/dng/a4485-_DSC0026.dng
- Development observation: 较强版本能显示更多上衣、自行车和路面。 脸仍然暗，落日剪影和金黄天空的对比减弱；保留夕照气氛可能更适合原片。

## Rebuild

From the project root, with the frozen historical outputs present:

```sh
venv/bin/python frontend/build_data.py
```

The builder verifies the pinned manual-study receipt/freeze/source manifest, exact per-photo record identity, all108native PNG hashes and dimensions, inherited frozen control hashes, saved strong preview/crop hashes, and every copied file. No native PNGs are copied into this static directory. The separate frontend/data_manifest.json records all source/copy bindings and the builder hash.
